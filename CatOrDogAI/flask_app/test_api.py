
import requests

image_path = r"C:\Users\Drew\Downloads\CatsandDogs\catsvsdogs\test\cats\cat.9875.jpg"

with open(image_path, "rb") as image:
    response = requests.post(
        "http://127.0.0.1:5000/predict",
        files={"image": image}
    )

print("Status Code:", response.status_code)
print("Response:", response.json())

