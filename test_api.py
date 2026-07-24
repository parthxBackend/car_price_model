import urllib.request
import urllib.error
import json

# The URL of your local server
url = 'http://127.0.0.1:5000/predict'

# The fake data an Android app might send
car_data = {
    'brand': 'Maruti', 
    'model': 'Alto', 
    'vehicle_age': 5, 
    'km_driven': 50000,
    'seller_type': 'Individual', 
    'fuel_type': 'Petrol', 
    'transmission_type': 'Manual',
    'mileage': 20.0, 
    'engine': 800, 
    'max_power': 47.0, 
    'seats': 5
}

data_encoded = json.dumps(car_data).encode('utf-8')
req = urllib.request.Request(url, data=data_encoded, headers={'Content-Type': 'application/json'})

print("Sending data to the API...")
try:
    with urllib.request.urlopen(req) as response:
        result = json.loads(response.read().decode('utf-8'))
        print("Success! The API responded with:")
        print(result)
except urllib.error.HTTPError as e:
    # This will now print the EXACT error message the server sent back
    print("The API crashed! Here is the exact reason from the server:")
    print(e.read().decode('utf-8'))
except Exception as e:
    print("Network Error:", e)
