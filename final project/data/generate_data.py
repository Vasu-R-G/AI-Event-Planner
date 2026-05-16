import pandas as pd
import numpy as np
import os
import random

def generate_synthetic_data(num_records=2000):
    np.random.seed(42)
    random.seed(42)
    
    event_types = ['Wedding', 'Corporate', 'Birthday', 'Anniversary']
    cities = ['Bangalore', 'Mumbai', 'Delhi', 'Chennai', 'Hyderabad']
    
    data = []
    
    for i in range(num_records):
        event_type = random.choice(event_types)
        city = random.choice(cities)
        
        # Base budgets based on event type
        if event_type == 'Wedding':
            total_budget = np.random.uniform(500000, 5000000)
            venue_pct = np.random.uniform(0.3, 0.45)
            catering_pct = np.random.uniform(0.2, 0.35)
            decor_pct = np.random.uniform(0.1, 0.2)
            photo_pct = np.random.uniform(0.05, 0.15)
        elif event_type == 'Corporate':
            total_budget = np.random.uniform(200000, 2000000)
            venue_pct = np.random.uniform(0.4, 0.5)
            catering_pct = np.random.uniform(0.2, 0.3)
            decor_pct = np.random.uniform(0.05, 0.1)
            photo_pct = np.random.uniform(0.05, 0.1)
        elif event_type == 'Birthday':
            total_budget = np.random.uniform(50000, 500000)
            venue_pct = np.random.uniform(0.2, 0.3)
            catering_pct = np.random.uniform(0.3, 0.45)
            decor_pct = np.random.uniform(0.15, 0.25)
            photo_pct = np.random.uniform(0.05, 0.1)
        else: # Anniversary
            total_budget = np.random.uniform(100000, 800000)
            venue_pct = np.random.uniform(0.25, 0.35)
            catering_pct = np.random.uniform(0.25, 0.4)
            decor_pct = np.random.uniform(0.1, 0.2)
            photo_pct = np.random.uniform(0.05, 0.15)
            
        # Normalize percentages just in case
        total_pct = venue_pct + catering_pct + decor_pct + photo_pct
        venue_cost = (venue_pct / total_pct) * total_budget
        catering_cost = (catering_pct / total_pct) * total_budget
        decor_cost = (decor_pct / total_pct) * total_budget
        photo_cost = (photo_pct / total_pct) * total_budget
        
        # Slightly jitter the costs
        misc_cost = np.random.uniform(0.01, 0.05) * total_budget
        
        # Adjust total budget to exactly match the sum
        total_budget = venue_cost + catering_cost + decor_cost + photo_cost + misc_cost
        
        data.append({
            'event_id': f"EVT_{i:04d}",
            'event_type': event_type,
            'city': city,
            'total_budget': round(total_budget, 2),
            'venue_cost': round(venue_cost, 2),
            'catering_cost': round(catering_cost, 2),
            'decor_cost': round(decor_cost, 2),
            'photography_cost': round(photo_cost, 2),
            'misc_cost': round(misc_cost, 2)
        })
        
    df = pd.DataFrame(data)
    os.makedirs('data/raw', exist_ok=True)
    df.to_csv('data/raw/events.csv', index=False)
    print(f"Generated {num_records} synthetic records and saved to data/raw/events.csv")

if __name__ == "__main__":
    generate_synthetic_data()
