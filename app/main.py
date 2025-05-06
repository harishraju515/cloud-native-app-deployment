from fastapi import FastAPI
from app.schemas import ShipmentFeatures
from app.model import predict

app = FastAPI()

@app.post("/predict")
def make_prediction(data: ShipmentFeatures):
    features = [
        data.Warehouse_block,
        data.Mode_of_Shipment,
        data.Customer_care_calls,
        data.Customer_rating,
        data.Cost_of_the_Product,
        data.Prior_purchases,
        data.Product_importance,
        data.Gender,
        data.Discount_offered,
        data.Weight_in_gms
    ]
    prediction = predict(features)
    return {"Reached_on_Time_Y_N": prediction}
