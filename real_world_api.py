import googlemaps
from datetime import datetime

# You would put your real API key here
API_KEY = 'YOUR_GOOGLE_MAPS_API_KEY'
gmaps = googlemaps.Client(key=API_KEY)

def get_real_congestion_data(origin, destination):
    """
    This function replaces 'get_google_maps_data' when deployed in the real world.
    It asks Google: 'How long does it take to travel this road segment right now?'
    """
    now = datetime.now()
    
    # Request traffic data
    directions_result = gmaps.distance_matrix(
        origins=origin,
        destinations=destination,
        mode="driving",
        departure_time=now,
        traffic_model="best_guess"
    )
    
    # Extract data
    element = directions_result['rows'][0]['elements'][0]
    
    # "duration" is the time it takes with NO traffic (Free flow)
    # "duration_in_traffic" is the time it takes RIGHT NOW
    normal_duration = element['duration']['value']      # e.g., 60 seconds
    current_duration = element['duration_in_traffic']['value'] # e.g., 120 seconds
    
    # Calculate Congestion Ratio
    # If it takes 2x longer than normal, congestion is high.
    # We normalize this to a 0.0 - 1.0 scale for the AI.
    
    if current_duration <= normal_duration:
        congestion_score = 0.0 # Green (No Traffic)
    else:
        # Example: (120 - 60) / 120 = 0.5 (50% Congestion)
        congestion_score = (current_duration - normal_duration) / current_duration
        
    return round(congestion_score, 2)

# --- EXAMPLE USAGE ---
if __name__ == "__main__":
    # Example coordinates leading to Rasoma Square (Start -> End of road segment)
    start_loc = "22.747970, 75.898863"
    end_loc   = "22.748375, 75.898380"
    
    print("Fetching real world data...")
    # This would cost money if you ran it!
    # congestion = get_real_congestion_data(start_loc, end_loc)
    # print(f"Current Congestion Score: {congestion}")