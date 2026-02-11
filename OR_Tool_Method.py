"""
Vehicle Routing Problem with Time Windows (VRPTW) Solver
Optimizes delivery routes using Google OR-Tools
FEATURES:
- Strict Duty Limit: 14 Hours (840 mins)
- Strict Drive Limit: 10 Hours (600 mins) [Auto-retries with higher limit if impossible]
- Output: Excel file with Summary, Routes, and Stop Details
"""

import pandas as pd
import numpy as np
import os
import warnings
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# Suppress Excel warnings
warnings.simplefilter("ignore")

def load_and_prepare_data(orders_file: str, distances_file: str, target_day: str):
    """Load and clean data."""
    if orders_file.endswith('.xlsx') or orders_file.endswith('.xls'):
        orders_df = pd.read_excel(orders_file)
    else:
        try: orders_df = pd.read_csv(orders_file)
        except: orders_df = pd.read_csv(orders_file, encoding='cp1252')
    
    orders_df.columns = orders_df.columns.str.strip()
    for col in ['TOZIP', 'DayOfWeek']:
        if col in orders_df.columns:
            orders_df[col] = orders_df[col].astype(str).str.strip()
    
    orders_df = orders_df[orders_df['DayOfWeek'] == target_day].copy()
    if len(orders_df) == 0:
        raise ValueError(f"No orders found for {target_day}")
    
    print(f"Found {len(orders_df)} orders for {target_day}")
    
    if distances_file.endswith('.xlsx') or distances_file.endswith('.xls'):
        distances_df = pd.read_excel(distances_file, index_col=0)
    else:
        try: distances_df = pd.read_csv(distances_file, index_col=0)
        except: distances_df = pd.read_csv(distances_file, encoding='cp1252', index_col=0)
    
    distances_df.index = distances_df.index.astype(str).str.strip()
    distances_df.columns = distances_df.columns.astype(str).str.strip()
    
    return orders_df, distances_df

def calculate_service_time(volume: float) -> int:
    return max(int(0.03 * volume), 30)

def create_data_model(orders_file: str, distances_file: str, target_day: str, 
                      current_drive_limit: int, depot_zip: str = '1887') -> dict:
    orders_df, distances_df = load_and_prepare_data(orders_file, distances_file, target_day)
    
    locations = [depot_zip] + orders_df['TOZIP'].tolist()
    num_locations = len(locations)
    distance_matrix = np.zeros((num_locations, num_locations))
    
    # Fill Distance Matrix
    for i, loc_i in enumerate(locations):
        for j, loc_j in enumerate(locations):
            if loc_i in distances_df.index and loc_j in distances_df.columns:
                distance_matrix[i][j] = distances_df.loc[loc_i, loc_j]
            else:
                # Use a high penalty for missing links, but not infinite to allow start
                distance_matrix[i][j] = 0 if i == j else 10000 
    
    speed_mph = 40
    time_matrix = (distance_matrix / speed_mph * 60).astype(int)
    
    demands = [0] + orders_df['CUBE'].tolist()
    service_times = [0] + [calculate_service_time(vol) for vol in orders_df['CUBE']]
    
    data = {
        'distance_matrix': distance_matrix.tolist(),
        'time_matrix': time_matrix.tolist(),
        'service_times': service_times,
        'demands': demands,
        'vehicle_capacities': [3200] * num_locations,
        'num_vehicles': num_locations,
        'depot': 0,
        'max_duty_time': 840,           # 14 Hours
        'max_drive_time': current_drive_limit, 
        'locations': locations,
        'orders_df': orders_df
    }
    return data

def print_solution(data, manager, routing, solution, drive_limit):
    print('\n' + '-'*60)
    print(f'SOLUTION FOUND (Drive Limit: {drive_limit/60}h)')
    print('-'*60)
    total_distance = 0
    routes_used = 0
    
    for vehicle_id in range(data['num_vehicles']):
        index = routing.Start(vehicle_id)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue
        routes_used += 1
        route_distance = 0
        while not routing.IsEnd(index):
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_distance += routing.GetArcCostForVehicle(previous_index, index, vehicle_id)
        total_distance += route_distance
        
    print(f"Total Distance: {total_distance:.2f} miles")
    print(f"Vehicles Used:  {routes_used}")

def export_solution_to_excel(data, manager, routing, solution, output_file, status_note):
    total_distance = 0
    routes_used = 0
    
    time_dimension = routing.GetDimensionOrDie('Time')
    drive_dimension = routing.GetDimensionOrDie('DriveTime')
    
    routes_data = []
    stops_data = []
    
    for vehicle_id in range(data['num_vehicles']):
        index = routing.Start(vehicle_id)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue
            
        routes_used += 1
        route_distance = 0
        route_load = 0
        stop_sequence = 0
        
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            time_val = solution.Min(time_dimension.CumulVar(index))
            
            if node_index != 0:
                stops_data.append({
                    'Vehicle': vehicle_id + 1,
                    'Stop_Sequence': stop_sequence,
                    'Zip_Code': data['locations'][node_index],
                    'Load_ft3': data['demands'][node_index],
                    'Service_Time_min': data['service_times'][node_index],
                    'Arrival_Time_min': time_val,
                    'Arrival_Time_Clock': f"{int(time_val // 60) + 8}:{int(time_val % 60):02d}"
                })
                stop_sequence += 1
            
            route_load += data['demands'][node_index]
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_distance += routing.GetArcCostForVehicle(previous_index, index, vehicle_id)
            
        total_distance += route_distance
        
        end_index = routing.End(vehicle_id)
        total_duty = solution.Min(time_dimension.CumulVar(end_index))
        total_drive = solution.Min(drive_dimension.CumulVar(end_index))
        
        routes_data.append({
            'Vehicle': vehicle_id + 1,
            'Stops': stop_sequence,
            'Distance_miles': round(route_distance, 2),
            'Load_ft3': round(route_load, 2),
            'Duty_Time_hrs': round(total_duty / 60, 2),
            'Drive_Time_hrs': round(total_drive / 60, 2),
            'Status': status_note
        })
        
    summary_data = [{'Metric': 'Total Distance', 'Value': total_distance},
                    {'Metric': 'Vehicles Used', 'Value': routes_used},
                    {'Metric': 'Constraint Used', 'Value': status_note}]
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
        pd.DataFrame(routes_data).to_excel(writer, sheet_name='Route_Summary', index=False)
        pd.DataFrame(stops_data).to_excel(writer, sheet_name='Detailed_Stops', index=False)
    
    print(f"✓ Saved: {output_file}")

def get_solution_metrics(data, manager, routing, solution, day, status_note):
    total_distance = 0
    routes_used = 0
    total_load = 0
    max_drive = 0
    drive_dimension = routing.GetDimensionOrDie('DriveTime')
    
    for vehicle_id in range(data['num_vehicles']):
        index = routing.Start(vehicle_id)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue
        routes_used += 1
        route_dist = 0
        route_load = 0
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            route_load += data['demands'][node_index]
            prev = index
            index = solution.Value(routing.NextVar(index))
            route_dist += routing.GetArcCostForVehicle(prev, index, vehicle_id)
        total_distance += route_dist
        total_load += route_load
        drive_time = solution.Min(drive_dimension.CumulVar(routing.End(vehicle_id)))
        if drive_time > max_drive: max_drive = drive_time
            
    return {
        'Day': day,
        'Total_Distance': round(total_distance, 2),
        'Vehicles': routes_used,
        'Max_Drive_Time_hrs': round(max_drive/60, 2),
        'Note': status_note
    }

def solve_with_retry(orders_file, distances_file, target_day):
    print(f"\n{'='*80}")
    print(f"Processing {target_day}...")
    
    # Try 10 Hours, then 11, then 12
    limits_to_try = [600, 660, 720] # 10h, 11h, 12h
    
    for drive_limit in limits_to_try:
        data = create_data_model(orders_file, distances_file, target_day, drive_limit)
        manager = pywrapcp.RoutingIndexManager(len(data['distance_matrix']), data['num_vehicles'], data['depot'])
        routing = pywrapcp.RoutingModel(manager)
        
        # 1. Distance
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return int(data['distance_matrix'][from_node][to_node])
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # 2. Time (Duty) - Allow 24h slack
        def time_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return int(data['time_matrix'][from_node][to_node] + data['service_times'][from_node])
        time_callback_index = routing.RegisterTransitCallback(time_callback)
        routing.AddDimension(time_callback_index, 1440, data['max_duty_time'], False, 'Time')
        
        # 3. Drive Time (Strict)
        def drive_time_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return int(data['time_matrix'][from_node][to_node])
        drive_callback_index = routing.RegisterTransitCallback(drive_time_callback)
        routing.AddDimension(drive_callback_index, 0, data['max_drive_time'], True, 'DriveTime')

        # 4. Capacity
        def demand_callback(from_index):
            from_node = manager.IndexToNode(from_index)
            return data['demands'][from_node]
        demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
        routing.AddDimensionWithVehicleCapacity(demand_callback_index, 0, data['vehicle_capacities'], True, 'Capacity')
        
        # Search Parameters
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
        search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        search_parameters.time_limit.seconds = 30 # Quick check first
        
        print(f"  > Attempting with {drive_limit/60}h Drive Limit...")
        solution = routing.SolveWithParameters(search_parameters)
        
        if solution:
            status = "OK (10h)" if drive_limit == 600 else f"RELAXED ({drive_limit/60}h)"
            print_solution(data, manager, routing, solution, drive_limit)
            output_file = f"ortools_solution_{target_day}.xlsx"
            export_solution_to_excel(data, manager, routing, solution, output_file, status)
            return get_solution_metrics(data, manager, routing, solution, target_day, status)
        else:
            print(f"    - Failed with {drive_limit/60}h limit.")
    
    print(f"❌ CRITICAL: No solution found for {target_day} even with 12h limit.")
    return None

def solve_weekly(orders_file, distances_file):
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
    metrics = []
    
    for day in days:
        try:
            m = solve_with_retry(orders_file, distances_file, day)
            if m: metrics.append(m)
        except Exception as e:
            print(f"Error {day}: {e}")
            import traceback
            traceback.print_exc()
            
    if metrics:
        df = pd.DataFrame(metrics)
        totals = {
            'Day': 'TOTAL',
            'Total_Distance': df['Total_Distance'].sum(),
            'Vehicles': df['Vehicles'].sum(),
            'Max_Drive_Time_hrs': df['Max_Drive_Time_hrs'].max(),
            'Note': 'Aggregated'
        }
        df = pd.concat([df, pd.DataFrame([totals])], ignore_index=True)
        print("\nWEEKLY SUMMARY")
        print(df)
        df.to_excel("ortools_weekly_summary.xlsx", index=False)
        print("✓ Weekly summary saved.")

if __name__ == "__main__":
    input_folder = r"C:\School MS EMT\Research\Vehicle Delivery"
    output_folder = r"C:\School MS EMT\Research\Vehicle Delivery\OR Tools Method"
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    os.chdir(output_folder)
    
    orders_file = os.path.join(input_folder, "deliveries.xlsx")
    distances_file = os.path.join(input_folder, "distances.xlsx")
    
    solve_weekly(orders_file, distances_file)