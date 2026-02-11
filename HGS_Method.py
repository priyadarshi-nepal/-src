"""
Vehicle Routing Problem with Time Windows (VRPTW) Solver
Compatible with: PyVRP v0.12.2+
CONSTRAINTS: 
- Total Duty Time <= 14 Hours (Strict)
- Total Driving Time <= 11 Hours (Strict - Enforced via Auto-Correction)
- Depot Open 24 Hours
- First delivery at 8:00 AM
- Optimization Time: 5 Minutes (300s) per day
"""

import pandas as pd
import numpy as np
import os
from pyvrp import Model
from pyvrp.stop import MaxRuntime
from typing import List
import warnings
import sys

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
SIM_START_HOUR = 4    # 4:00 AM (Start of Shift)
TIME_SHIFT_MIN = 240  # 8:00 AM relative to 4:00 AM
ABSOLUTE_MAX_DUTY = 840 # 14 Hours
ABSOLUTE_MAX_DRIVE = 660 # 11 Hours
AVG_SPEED_MPH = 40

def safe_get_distance(solution_obj):
    """Safety helper to get distance regardless of PyVRP version."""
    if hasattr(solution_obj, 'distance'):
        val = solution_obj.distance
        if callable(val): return val()
        return val
    if hasattr(solution_obj, 'cost'):
        val = solution_obj.cost
        if callable(val): return val()
        return val
    return getattr(solution_obj, 'distance', 0)

def load_and_prepare_data(orders_file: str, distances_file: str, target_day: str):
    """Load CSV/Excel files and prepare data for the routing model."""
    if orders_file.endswith('.xlsx') or orders_file.endswith('.xls'):
        orders_df = pd.read_excel(orders_file)
    else:
        try:
            orders_df = pd.read_csv(orders_file)
        except:
            try:
                orders_df = pd.read_csv(orders_file, encoding='latin-1')
            except:
                orders_df = pd.read_csv(orders_file, encoding='cp1252')
    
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
        try:
            distances_df = pd.read_csv(distances_file, index_col=0)
        except:
            try:
                distances_df = pd.read_csv(distances_file, encoding='latin-1', index_col=0)
            except:
                distances_df = pd.read_csv(distances_file, encoding='cp1252', index_col=0)
    
    distances_df.index = distances_df.index.astype(str).str.strip()
    distances_df.columns = distances_df.columns.astype(str).str.strip()
    
    return orders_df, distances_df

def calculate_service_time(volume: float) -> int:
    """Calculate service time based on volume."""
    calculated_time = 0.03 * volume
    return max(int(calculated_time), 30)

def format_minutes_to_time(minutes_from_start: int) -> str:
    """Convert simulation minutes (from 4:00 AM) to clock string."""
    total_minutes = (SIM_START_HOUR * 60) + minutes_from_start
    if total_minutes < 0: total_minutes += 1440
    total_minutes = int(total_minutes % 1440)
    hours = total_minutes // 60
    mins = total_minutes % 60
    period = "AM" if hours < 12 else "PM"
    display_hours = hours if hours <= 12 else hours - 12
    if display_hours == 0: display_hours = 12
    return f"{display_hours}:{mins:02d} {period}"

def create_pyvrp_model(orders_df, distances_df, depot_zip, current_max_duty):
    """
    Create PyVRP model with a dynamic duty limit.
    Uses strict OBJECT referencing to avoid KeyErrors.
    """
    locations = [depot_zip] + orders_df['TOZIP'].tolist()
    num_locations = len(locations)
    
    distance_matrix = np.zeros((num_locations, num_locations), dtype=int)
    for i, loc_i in enumerate(locations):
        for j, loc_j in enumerate(locations):
            if loc_i in distances_df.index and loc_j in distances_df.columns:
                distance_matrix[i][j] = int(distances_df.loc[loc_i, loc_j])
            else:
                distance_matrix[i][j] = 0 if i == j else 100000 
    
    speed_mph = AVG_SPEED_MPH
    duration_matrix = (distance_matrix / speed_mph * 60).astype(int)
    
    model = Model()
    nodes = [] 
    
    # --- Dynamic Depot Window ---
    # This forces the solver to respect the tighter limit calculated by the Manager
    depot = model.add_depot(x=0, y=0, tw_early=0, tw_late=int(current_max_duty), name="Depot")
    nodes.append(depot)
    
    client_tw_early = TIME_SHIFT_MIN 
    client_tw_late = int(current_max_duty)
    
    for idx in range(1, num_locations):
        volume = orders_df.iloc[idx - 1]['CUBE']
        service_time = calculate_service_time(volume)
        client = model.add_client(
            x=idx, y=idx, delivery=int(volume),
            service_duration=service_time,
            tw_early=client_tw_early, tw_late=client_tw_late,
            name=locations[idx]
        )
        nodes.append(client)
    
    model.add_vehicle_type(num_available=num_locations, capacity=3200)
    
    # --- EDGE CONFIGURATION ---
    # Strictly use the 'nodes' list containing actual objects to avoid KeyErrors
    for i in range(num_locations):
        for j in range(num_locations):
            dist = int(distance_matrix[i][j])
            dur = int(duration_matrix[i][j])
            model.add_edge(nodes[i], nodes[j], distance=dist, duration=dur)
    
    data = {
        'locations': locations,
        'orders_df': orders_df,
        'distance_matrix': distance_matrix,
        'duration_matrix': duration_matrix,
        'num_locations': num_locations
    }
    
    return model, data

def analyze_solution(result, data):
    """Analyze solution to check for violations and format output."""
    solution = result.best
    routes = solution.routes()
    
    routes_details = []
    max_drive_time_found = 0
    violation_found = False
    
    for vehicle_id, route in enumerate(routes):
        route_distance = 0
        route_load = 0
        stops = []
        arrival_times = []
        
        # Extract visits (Indices or Objects)
        client_visits = [visit for visit in route]
        
        current_time = 0 
        prev_loc = 0
        depot_departure_time = 0
        pure_driving_time = 0
        
        if client_visits:
            # Handle timeline
            first_client = client_visits[0]
            # Ensure index access
            first_client_idx = first_client if isinstance(first_client, int) else first_client.x
            
            first_travel = data['duration_matrix'][0][first_client_idx]
            arrival_at_first = max(TIME_SHIFT_MIN, first_travel)
            depot_departure_time = arrival_at_first - first_travel
            current_time = arrival_at_first
            prev_loc = 0
            
            for i, client in enumerate(client_visits):
                client_idx = client if isinstance(client, int) else client.x
                
                if i == 0:
                    travel_time = data['duration_matrix'][0][client_idx]
                    route_distance += data['distance_matrix'][0][client_idx]
                    pure_driving_time += travel_time
                else:
                    travel_time = data['duration_matrix'][prev_loc][client_idx]
                    pure_driving_time += travel_time
                    current_time += travel_time
                    route_distance += data['distance_matrix'][prev_loc][client_idx]
                
                route_load += data['orders_df'].iloc[client_idx - 1]['CUBE']
                arrival_times.append(current_time)
                stops.append(client_idx)
                
                service_time = calculate_service_time(data['orders_df'].iloc[client_idx - 1]['CUBE'])
                current_time += service_time
                prev_loc = client_idx
                
            travel_back = data['duration_matrix'][prev_loc][0]
            pure_driving_time += travel_back
            current_time += travel_back
            route_distance += data['distance_matrix'][prev_loc][0]
        
        total_duty_time = current_time - depot_departure_time
        
        if pure_driving_time > max_drive_time_found:
            max_drive_time_found = pure_driving_time
            
        if pure_driving_time > ABSOLUTE_MAX_DRIVE:
            violation_found = True
            
        routes_details.append({
            'vehicle_id': vehicle_id,
            'stops': stops,
            'distance': route_distance,
            'load': route_load,
            'duration': total_duty_time,
            'pure_driving_time': pure_driving_time,
            'arrival_times': arrival_times,
            'depot_departure_formatted': format_minutes_to_time(depot_departure_time),
            'depot_return_formatted': format_minutes_to_time(current_time)
        })
        
    return routes_details, violation_found, max_drive_time_found

def export_solution_to_excel(result, data, routes_details, output_file):
    """Export the valid HGS solution to an Excel file."""
    total_distance = safe_get_distance(result.best)
    num_vehicles = len(result.best.routes())
    total_load = sum([r['load'] for r in routes_details])
    
    summary_data = [
        {'Metric': 'Total Distance (miles)', 'Value': round(total_distance, 2)},
        {'Metric': 'Number of Vehicles Used', 'Value': num_vehicles},
        {'Metric': 'Average Distance per Vehicle', 'Value': round(total_distance / num_vehicles, 2) if num_vehicles else 0},
    ]
    
    routes_data = []
    for route in routes_details:
        first_arrival = route['arrival_times'][0] if route['arrival_times'] else 0
        routes_data.append({
            'Vehicle': route['vehicle_id'] + 1,
            'Depot_Departure': route['depot_departure_formatted'],
            'First_Delivery': format_minutes_to_time(first_arrival),
            'Depot_Return': route['depot_return_formatted'],
            'Total_Distance_miles': round(route['distance'], 2),
            'Total_Duty_Time_hrs': round(route['duration'] / 60, 2),
            'Total_Driving_Time_hrs': round(route['pure_driving_time'] / 60, 2),
            'Status': 'VALID' if route['pure_driving_time'] <= ABSOLUTE_MAX_DRIVE else 'VIOLATION',
            'Stops': len(route['stops'])
        })
    
    stops_data = []
    for route in routes_details:
        for i, (stop, arrival_time) in enumerate(zip(route['stops'], route['arrival_times']), 1):
            stops_data.append({
                'Vehicle': route['vehicle_id'] + 1,
                'Stop_Sequence': i,
                'Zip_Code': data['locations'][stop],
                'Arrival_Time': format_minutes_to_time(arrival_time),
                'Load_ft3': data['orders_df'].iloc[stop - 1]['CUBE'],
                'Service_Time_min': calculate_service_time(data['orders_df'].iloc[stop - 1]['CUBE']),
            })
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
        pd.DataFrame(routes_data).to_excel(writer, sheet_name='Route_Summary', index=False)
        pd.DataFrame(stops_data).to_excel(writer, sheet_name='Detailed_Stops', index=False)
    
    print(f"\n✓ Valid results exported to: {output_file}")

def print_console_summary(routes_details):
    print('\n' + '='*80)
    print('FINAL VALID SOLUTION SUMMARY')
    print('='*80)
    for route in routes_details:
        vid = route['vehicle_id'] + 1
        dist = route['distance']
        duty = route['duration'] / 60
        drive = route['pure_driving_time'] / 60
        print(f"Vehicle {vid}: Dist {dist:.1f} mi | Duty {duty:.2f} h | Drive {drive:.2f} h | Status: OK")

def solve_with_auto_correction(orders_file, distances_file, day, time_limit):
    """
    Solves the VRP. If violations are found, strictly reduces Duty Time and re-solves.
    """
    print(f"\n{'='*80}")
    print(f"Solving for {day} (Auto-Correction Mode Enabled)")
    print('='*80)
    
    orders_df, distances_df = load_and_prepare_data(orders_file, distances_file, day)
    
    # Start with max allowed duty
    current_max_duty = ABSOLUTE_MAX_DUTY 
    attempt = 1
    
    while True:
        print(f"\n► Attempt {attempt}: Solving with Max Duty Window = {current_max_duty/60:.2f} hours (Time limit: {time_limit}s)...")
        
        # Create model with dynamic duty constraint
        model, data = create_pyvrp_model(orders_df, distances_df, '1887', current_max_duty)
        
        # Run Solver
        result = model.solve(stop=MaxRuntime(time_limit), display=False)
        
        # Check for Driving Violations
        routes_details, violation, max_drive = analyze_solution(result, data)
        
        if not violation:
            print(f"\n✓ SUCCESS: Solution found with NO violations.")
            print_console_summary(routes_details)
            export_solution_to_excel(result, data, routes_details, f"hgs_solution_{day}.xlsx")
            
            total_dist = safe_get_distance(result.best)
            return {
                'Day': day,
                'Total_Distance': round(total_dist, 2),
                'Vehicles': len(routes_details),
                'Max_Drive_Time': round(max_drive/60, 2)
            }
        
        # If violation found:
        print(f"\n⚠ VIOLATION DETECTED: Max driving time was {max_drive/60:.2f} hours (Limit 11.00)")
        print(f"  > The solver used a route that was too drive-heavy.")
        
        # Strategy: Reduce the allowed DUTY time to force the solver to break up long routes.
        # We reduce by 30 minutes each time, or by the excess drive time if larger.
        reduction = max(30, (max_drive - ABSOLUTE_MAX_DRIVE) + 15)
        current_max_duty -= reduction
        
        if current_max_duty < 480: # Safety break (less than 8 hours duty)
            print("\n❌ CRITICAL: Cannot find valid solution even with extremely short shifts.")
            return None
            
        print(f"  > TIGHTENING CONSTRAINTS: Reducing Max Duty Time by {reduction} mins.")
        print(f"  > New Max Duty Limit: {current_max_duty/60:.2f} hours.")
        attempt += 1

def solve_weekly_hgs_vrptw(orders_file: str, distances_file: str, days: List[str] = None, time_limit: int = 300):
    if days is None: days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
    
    weekly_metrics = []
    for day in days:
        try:
            metrics = solve_with_auto_correction(orders_file, distances_file, day, time_limit)
            if metrics: weekly_metrics.append(metrics)
        except Exception as e:
            print(f"\n✗ Error processing {day}: {e}")
            import traceback
            traceback.print_exc()

    if weekly_metrics:
        print("\n" + "="*80)
        print("WEEKLY SUMMARY (ALL ROUTES VALID)")
        print("="*80)
        print(pd.DataFrame(weekly_metrics).to_string(index=False))

if __name__ == "__main__":
    # 1. Set your specific input and output paths
    input_folder = r"C:\School MS EMT\Research\Vehicle Delivery"
    output_folder = r"C:\School MS EMT\Research\Vehicle Delivery\HGS Method"
    
    # 2. Define input file locations
    orders_file = os.path.join(input_folder, "deliveries.xlsx")
    distances_file = os.path.join(input_folder, "distances.xlsx")
    
    # 3. Create the output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output directory: {output_folder}")
    
    # 4. Change the "working directory" to the output folder
    # This forces all generated Excel files to be saved here automatically.
    os.chdir(output_folder)
    print(f"Output location set to: {os.getcwd()}")
    
    # 5. Run the solver (5 Minutes per day)
    solve_weekly_hgs_vrptw(orders_file, distances_file, time_limit=300)