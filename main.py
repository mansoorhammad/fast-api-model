from logger import logger
from helper import classify_image

from PIL import Image
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

# initialize FastAPI app
app = FastAPI()

# serves HTML through Jinja2 interface
templates = Jinja2Templates(directory="templates")

# route to serve HTML page for uploading an image for inference
@app.get("/", response_class=HTMLResponse)
async def get_image_upload_form(request: Request):

    # logs request IP address that connects to the endpoint
    client_ip = request.client.host
    logger.info(f"{client_ip} - {request.method} {request.url.path}")

    return templates.TemplateResponse("upload_image.html", {"request": request})

# route to handle image upload and classification
@app.post("/predict/", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    try:
        # log the incoming request
        logger.info(f"Received file: {file.filename}, Content-Type: {file.content_type}")
        
        # validate image format
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(status_code=400, detail="Invalid image format. Only JPEG and PNG are allowed.")
        # read the image
        image_data = await file.read()
        image = Image.open(BytesIO(image_data))

        # classify the image using DenseNet121
        prediction = classify_image(image)
        # log the model prediction
        logger.info(f"Prediction for {file.filename}: {prediction}")
        # return the HTML response with the prediction
        return templates.TemplateResponse("upload_image.html", {"request": request, "prediction": prediction})

    # raises and logs exceptions that occur during image processing/inference
    except Exception as e:
        logger.error(f"Error processing file {file.filename}: {e}")
        raise HTTPException(status_code=500, detail="Error processing the image.")
