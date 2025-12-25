import modal
from fastapi import FastAPI, HTTPException, Header, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl
import torch
from torchvision import transforms
from PIL import Image
import requests
from io import BytesIO
import uuid
import os

# Modal setup
app = modal.App("kiwi-modal-server")

# Definisikan image dengan dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]",
        "torch",
        "torchvision",
        "pillow",
        "requests",
        "pydantic"
    )
    .add_local_file("model_builder.py", "/root/model_builder.py")
    .add_local_file("models/effnetb0_freshvisionv0_10_epochs.pt", "/root/models/effnetb0_freshvisionv0_10_epochs.pt")
)

# Data nutrisi
NUTRITION_DATA = {
    'Fresh Apple': {
        'macronutrients': {
            'calories': 99.2,
            'protein': 0.8,
            'carbs': 23.3,
            'fats': 0.3,
            'water': 140.2,
            'fiber': 1.5
        },
        'micronutrients': {
            'vitamin_c': 96.7,
            'thiamin': 0.1,
            'niacin': 0.4,
            'vitamin_b6': 0.2
        },
        'macrominerals': {
            'magnesium': 22.1,
            'phosphorus': 8.9,
            'potassium': 226.0,
            'calcium': 20.6
        }
    },
    'Fresh Banana': {
        'macronutrients': {
            'calories': 147.0,
            'protein': 1.8,
            'carbs': 38.0,
            'fats': 0.5,
            'water': 132.0,
            'fiber': 3.5
        },
        'micronutrients': {
            'vitamin_c': 14.7,
            'thiamin': 0.4,
            'niacin': 1.2,
            'vitamin_b6': 0.5
        },
        'macrominerals': {
            'magnesium': 41.3,
            'phosphorus': 33.0,
            'potassium': 537.0,
            'calcium': 8.3
        }
    },
    'Fresh Orange': {
        'macronutrients': {
            'calories': 82.0,
            'protein': 1.6,
            'carbs': 21.0,
            'fats': 0.2,
            'water': 146.0,
            'fiber': 4.0
        },
        'micronutrients': {
            'vitamin_c': 82.7,
            'thiamin': 0.2,
            'niacin': 0.5,
            'vitamin_b6': 0.1
        },
        'macrominerals': {
            'magnesium': 18.2,
            'phosphorus': 28.1,
            'potassium': 237.6,
            'calcium': 74.3
        }
    }
}

# Request/Response models
class PredictionRequest(BaseModel):
    link: HttpUrl

class ErrorResponse(BaseModel):
    status: str
    error: str
    message: str
    request_id: str | None = None

class PredictionResponse(BaseModel):
    status: str
    request_id: str
    data: dict

# Authorization helper
def verify_api_key(authorization: str = Header(None)) -> bool:
    if not authorization:
        return False
    
    # Expected format: "Bearer <api_key>"
    try:
        scheme, token = authorization.split()
        if scheme.lower() != "bearer":
            return False
        
        # Get API key from Modal secret or environment variable
        valid_api_key = os.environ.get("API_KEY", "your-secret-api-key")
        return token == valid_api_key
    except:
        return False
    
# Model class
@app.cls(
    image=image,
    secrets=[modal.Secret.from_name("api-secret")],
)
class KiwiModalServerModel:
    @modal.enter()
    def load_model(self):
        import model_builder as mb
        
        self.device = torch.device("cpu")
        self.class_names = [
            'Fresh Apple',
            'Fresh Banana',
            'Fresh Orange',
            'Rotten Apple',
            'Rotten Banana',
            'Rotten Orange'
        ]
        
        # Transform pipeline
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        self.transform = transforms.Compose([
            transforms.Resize(size=(224, 224)),
            transforms.ToTensor(),
            normalize
        ])
        
        # Load model
        self.model = mb.create_model_baseline_effnetb0(
            out_feats=len(self.class_names),
            device=self.device
        )
        self.model.load_state_dict(
            torch.load(
                "/root/models/effnetb0_freshvisionv0_10_epochs.pt",
                map_location="cpu"
            )
        )
        self.model.eval()
    
    def download_image(self, url: str) -> tuple[Image.Image | None, str | None]:
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            return img, None
        except requests.exceptions.Timeout:
            return None, "Image download timeout after 10 seconds"
        except requests.exceptions.RequestException as e:
            return None, f"Failed to download image: {str(e)}"
        except Exception as e:
            return None, f"Failed to process image: {str(e)}"
    
    @modal.method()
    def predict(self, image_url: str) -> dict:
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        
        # Download dan preprocess image
        img, error = self.download_image(image_url)
        if error:
            return {
                "status": "error",
                "error": "IMAGE_DOWNLOAD_FAILED",
                "message": error,
                "request_id": request_id
            }
        
        try:
            transformed = self.transform(img).to(self.device)
            
            # Inference
            with torch.inference_mode():
                logits = self.model(transformed.unsqueeze(dim=0))
                pred = torch.softmax(logits, dim=-1)
            
            # Get prediction
            predicted_idx = pred.argmax(dim=-1).item()
            predicted_class = self.class_names[predicted_idx]
            confidence = pred.max().item()
            
            # Build response
            response_data = {
                "identification": {
                    "predicted_label": predicted_class,
                    "confidence_score": round(confidence, 4)
                }
            }
            
            # Add nutrition data if fresh fruit
            if predicted_class.startswith('Fresh'):
                nutrition = NUTRITION_DATA.get(predicted_class, {})
                response_data['macronutrients'] = nutrition.get('macronutrients', {})
                response_data['micronutrients'] = nutrition.get('micronutrients', {})
                response_data['macrominerals'] = nutrition.get('macrominerals', {})
            
            return {
                "status": "success",
                "request_id": request_id,
                "data": response_data
            }
        except Exception as e:
            return {
                "status": "error",
                "error": "PREDICTION_FAILED",
                "message": f"Model inference error: {str(e)}",
                "request_id": request_id
            }
        finally:
            # Explicit Remove Image
            if img is not None:
                img.close()
            if transformed is not None:
                del transformed

# FastAPI app
web_app = FastAPI(
    title="Kiwi Modal Server API",
    description="Fruit freshness detection API with nutrition information"
)

@web_app.get("/")
async def root():
    return {
        "message": "Kiwi Modal Server API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict (POST)",
            "health": "/health (GET)"
        }
    }

@web_app.post("/predict")
async def predict_freshness(
    request: PredictionRequest,
    authorization: str = Header(None)
):
    
    # Verify API key
    if not verify_api_key(authorization):
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={
                "status": "error",
                "error": "UNAUTHORIZED",
                "message": "Invalid or missing API key",
                "request_id": None
            }
        )
    
    try:
        # Call Modal function
        model = KiwiModalServerModel()
        result = model.predict.remote(image_url=str(request.link))
        
        # Check if result is error
        if result.get("status") == "error":
            status_code = status.HTTP_400_BAD_REQUEST
            if result.get("error") == "IMAGE_DOWNLOAD_FAILED":
                status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
            
            return JSONResponse(
                status_code=status_code,
                content=result
            )
        
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=result
        )
    except Exception as e:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "error": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred",
                "request_id": f"req_{uuid.uuid4().hex[:12]}"
            }
        )

@web_app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "kiwi-modal-server",
        "version": "1.0.0"
    }

# Deploy FastAPI ke Modal
@app.function(
    image=image,
    secrets=[modal.Secret.from_name("api-secret")]
)
@modal.asgi_app()
def fastapi_app():
    return web_app