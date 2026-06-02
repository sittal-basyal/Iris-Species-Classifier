from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import numpy as np
import pickle
import uvicorn
from pathlib import Path

# Initialize FastAPI app
app = FastAPI(title="Iris Species Prediction API")

# Setup templates and static files
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load the trained model
model_path = Path("species_model.pkl")
if model_path.exists():
    with open(model_path, 'rb') as file:
        model = pickle.load(file)
    print("Model loaded successfully!")
else:
    print(f"Model file not found at {model_path}")
    model = None

# Species names
species_names = ['setosa', 'versicolor', 'virginica']

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the home page"""
    return templates.TemplateResponse(
        "index.html", 
        {"request": request}
    )

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):
    """Make prediction based on input features"""
    
    if model is None:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": "Model not loaded. Please check the model file."
            }
        )
    
    try:
        # Prepare input data
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        
        # Make prediction
        prediction_idx = model.predict(features)[0]
        prediction_species = species_names[prediction_idx]
        
        # Get prediction probabilities if available
        probabilities = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            probabilities = {species: f"{prob:.2%}" for species, prob in zip(species_names, proba)}
        
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": prediction_species,
                "probabilities": probabilities,
                "features": {
                    "sepal_length": sepal_length,
                    "sepal_width": sepal_width,
                    "petal_length": petal_length,
                    "petal_width": petal_width
                }
            }
        )
    
    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": f"Prediction error: {str(e)}"
            }
        )

@app.get("/api/predict")
async def api_predict(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float
):
    """API endpoint for predictions"""
    
    if model is None:
        return {"error": "Model not loaded"}
    
    try:
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction_idx = model.predict(features)[0]
        prediction_species = species_names[prediction_idx]
        
        result = {
            "prediction": prediction_species,
            "prediction_code": int(prediction_idx),
            "features": {
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width
            }
        }
        
        # Add probabilities if available
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            result["probabilities"] = {
                species: float(prob) for species, prob in zip(species_names, proba)
            }
        
        return result
    
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)