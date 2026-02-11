"""
Vehicle Routing - RANDOM ASSIGNMENT GENERATOR
Strategy: Shuffle orders randomly and fill trucks until full or time limit reached.
CONSTRAINTS STRICTLY FOLLOWED:
- Capacity <= 3200
- Duty Time <= 14 Hours
- Driving Time <= 11 Hours
- First Delivery >= 8:00 AM
"""

import pandas as pd
import numpy as np
import os
import random
from typing import List
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
SIM_START_HOUR = 4    # 4:00 AM (Start of Shift)
TIME_SHIFT_MIN = 240  # 8:00 AM relative to 4:00 AM
ABSOLUTE_MAX_DUTY = 840 # 14 Hours
ABSOLUTE_MAX_DRIVE = 660 # 11 Hours
AVG_SPEED_MPH = 40
MAX_CAPACITY = 3200

def load_and_prepare_data(orders_file: str, distances_file: str, target_day: str):
    """Load CSV/Excel files and prepare data."""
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

def format_minutes_to_time(minutes_from_start: int) -> str:
    total_minutes = (SIM_START_HOUR * 60) + minutes_from_start
    if total_minutes < 0: total_minutes += 1440
    total_minutes = int(total_minutes % 1440)
    hours = total_minutes // 60
    mins = total_minutes % 60
    period = "AM" if hours < 12 else "PM"
    display_hours = hours if hours <= 12 else hours - 12
    if display_hours == 0: display_hours = 12
    return f"{display_hours}:{mins:02d} {period}"

def get_matrix_data(orders_df, distances_df, depot_zip):
    """Builds distance and duration matrices for easy lookup."""
    locations = [depot_zip] + orders_df['TOZIP'].tolist()
    num_locations = len(locations)
    
    # Map ZIP codes to matrix indices
    loc_to_idx = {loc: i for i, loc in enumerate(locations)}
    
    dist_matrix = np.zeros((num_locations, num_locations), dtype=int)
    for i, loc_i in enumerate(locations):
        for j, loc_j in enumerate(locations):
            if loc_i in distances_df.index and loc_j in distances_df.columns:
                dist_matrix[i][j] = int(distances_df.loc[loc_i, loc_j])
            else:
                dist_matrix[i][j] = 0 if i == j else 100000 
                
    dur_matrix = (dist_matrix / AVG_SPEED_MPH * 60).astype(int)
    
    return locations, dist_matrix, dur_matrix, loc_to_idx

def check_route_validity(route_indices, data_package):
    """
    Simulates a route to check if it violates any constraints.
    Returns: (IsValid, MetricsDict)
    """
    locations, dist_matrix, dur_matrix, orders_df = data_package
    
    if not route_indices:
        return True, {}

    total_dist = 0
    total_load = 0
    pure_drive_time = 0
    
    # 1. Capacity Check
    for idx in route_indices:
        # idx-1 because orders_df doesn't have depot at row 0
        total_load += orders_df.iloc[idx-1]['CUBE']
        
    if total_load > MAX_CAPACITY:
        return False, {'reason': 'Capacity'}

    # 2. Timeline Simulation
    current_time = 0
    prev_loc = 0 # Depot
    depot_departure_time = 0
    arrival_times = []
    
    # Travel to first stop
    first_stop = route_indices[0]
    travel_time = dur_matrix[0][first_stop]
    pure_drive_time += travel_time
    total_dist += dist_matrix[0][first_stop]
    
    # Enforce 8 AM Start
    arrival_at_first = max(TIME_SHIFT_MIN, travel_time)
    depot_departure_time = arrival_at_first - travel_time
    current_time = arrival_at_first
    
    prev_loc = first_stop
    
    # Process route
    for i, stop in enumerate(route_indices):
        if i > 0: # First stop already handled movement above
            travel = dur_matrix[prev_loc][stop]
            pure_drive_time += travel
            current_time += travel
            total_dist += dist_matrix[prev_loc][stop]
            prev_loc = stop
            
        arrival_times.append(current_time)
        
        # Service
        vol = orders_df.iloc[stop-1]['CUBE']
        serv = calculate_service_time(vol)
        current_time += serv
    
    # Return to Depot
    travel_back = dur_matrix[prev_loc][0]
    pure_drive_time += travel_back
    current_time += travel_back
    total_dist += dist_matrix[prev_loc][0]
    
    total_duty = current_time - depot_departure_time
    
    if total_duty > ABSOLUTE_MAX_DUTY:
        return False, {'reason': 'Duty Time'}
        
    if pure_drive_time > ABSOLUTE_MAX_DRIVE:
        return False, {'reason': 'Drive Time'}
        
    return True, {
        'distance': total_dist,
        'load': total_load,
        'duty_time': total_duty,
        'drive_time': pure_drive_time,
        'depot_depart': depot_departure_time,
        'depot_return': current_time,
        'arrival_times': arrival_times
    }

def solve_randomly(orders_file, distances_file, day):
    """Generates random routes while strictly checking feasibility."""
    print(f"\n{'='*80}")
    print(f"Generating RANDOM Routes for {day}")
    print('='*80)
    
    orders_df, distances_df = load_and_prepare_data(orders_file, distances_file, day)
    
    # Add an original index column to track orders after shuffling
    orders_df['Original_Idx'] = range(1, len(orders_df) + 1)
    
    # --- PREPARE DATA ---
    locations, dist_M, dur_M, loc_map = get_matrix_data(orders_df, distances_df, '1887')
    data_pkg = (locations, dist_M, dur_M, orders_df)
    
    # --- RANDOMIZE ---
    # We work with indices 1..N corresponding to the dataframe rows
    available_orders = list(orders_df['Original_Idx'])
    random.shuffle(available_orders) # <--- THE "DUMB" PART
    
    routes = []
    
    while available_orders:
        current_route = []
        truck_open = True
        
        while truck_open and available_orders:
            # Pick next random order
            next_order = available_orders[0]
            
            # Test if adding it breaks anything
            test_route = current_route + [next_order]
            is_valid, metrics = check_route_validity(test_route, data_pkg)
            
            if is_valid:
                # Add to truck
                current_route.append(next_order)
                available_orders.pop(0) # Remove from pool
            else:
                # Truck is full or limits reached
                truck_open = False
        
        # Finalize the route (calculate final metrics)
        _, final_metrics = check_route_validity(current_route, data_pkg)
        
        routes.append({
            'vehicle_id': len(routes),
            'stops': current_route,
            'metrics': final_metrics
        })
        
        print(f"Vehicle {len(routes)} created with {len(current_route)} stops. (Duty: {final_metrics['duty_time']/60:.1f}h)")

    return routes, orders_df, locations

def export_results(routes, orders_df, locations, day, output_file):
    summary_data = []
    routes_data = []
    stops_data = []
    
    total_dist = sum(r['metrics']['distance'] for r in routes)
    total_load = sum(r['metrics']['load'] for r in routes)
    
    # Summary
    summary_data.append({
        'Metric': 'Total Distance', 'Value': total_dist
    })
    summary_data.append({
        'Metric': 'Vehicles Used', 'Value': len(routes)
    })
    
    for r in routes:
        m = r['metrics']
        vid = r['vehicle_id'] + 1
        
        routes_data.append({
            'Vehicle': vid,
            'Stops': len(r['stops']),
            'Distance': m['distance'],
            'Duty_Time_Hrs': round(m['duty_time']/60, 2),
            'Drive_Time_Hrs': round(m['drive_time']/60, 2),
            'Load': m['load'],
            'Depot_Depart': format_minutes_to_time(m['depot_depart']),
            'Depot_Return': format_minutes_to_time(m['depot_return'])
        })
        
        for i, stop_idx in enumerate(r['stops']):
            # stop_idx is 1-based index from Original_Idx
            row = orders_df[orders_df['Original_Idx'] == stop_idx].iloc[0]
            
            stops_data.append({
                'Vehicle': vid,
                'Seq': i+1,
                'Zip': row['TOZIP'],
                'Load': row['CUBE'],
                'Arrival': format_minutes_to_time(m['arrival_times'][i])
            })

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
        pd.DataFrame(routes_data).to_excel(writer, sheet_name='Route_Summary', index=False)
        pd.DataFrame(stops_data).to_excel(writer, sheet_name='Detailed_Stops', index=False)
    
    print(f"Saved: {output_file}")
    return total_dist

if __name__ == "__main__":
    # --- PATH SETTINGS ---
    input_folder = r"C:\School MS EMT\Research\Vehicle Delivery"
    output_folder = r"C:\School MS EMT\Research\Vehicle Delivery\Random Method"
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    orders_file = os.path.join(input_folder, "deliveries.xlsx")
    distances_file = os.path.join(input_folder, "distances.xlsx")
    
    os.chdir(output_folder)
    
    weekly_stats = []
    
    for day in ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']:
        try:
            routes, df, locs = solve_randomly(orders_file, distances_file, day)
            dist = export_results(routes, df, locs, day, f"random_solution_{day}.xlsx")
            
            weekly_stats.append({
                'Day': day,
                'Total_Distance_Miles': dist,
                'Vehicles_Used': len(routes)
            })
            
        except Exception as e:
            print(f"Error {day}: {e}")

    # --- EXPORT WEEKLY SUMMARY ---
    print("\nWEEKLY RANDOM SUMMARY")
    weekly_df = pd.DataFrame(weekly_stats)
    print(weekly_df)
    
    # Calculate Totals
    totals = {
        'Day': 'TOTAL',
        'Total_Distance_Miles': weekly_df['Total_Distance_Miles'].sum(),
        'Vehicles_Used': weekly_df['Vehicles_Used'].sum()
    }
    weekly_df = pd.concat([weekly_df, pd.DataFrame([totals])], ignore_index=True)
    
    summary_file = "random_weekly_summary.xlsx"
    weekly_df.to_excel(summary_file, index=False)
    print(f"\n✓ Weekly summary exported to: {summary_file}")