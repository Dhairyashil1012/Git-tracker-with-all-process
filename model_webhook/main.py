import os
import shutil
from fastapi import FastAPI, UploadFile, File

app = FastAPI()

TARGET_DIR = "./models"

os.makedirs(TARGET_DIR, exist_ok=True)

@app.post("/upload-model")
async def upload_model(file: UploadFile = File(...)):

    temp_path = os.path.join(
        TARGET_DIR,
        "downloading_model.tmp"
    )

    final_path = os.path.join(
        TARGET_DIR,
        file.filename
    )

    try:

        # Save uploaded file
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Delete old models
        for existing_file in os.listdir(TARGET_DIR):

            if existing_file == "downloading_model.tmp":
                continue

            existing_file_path = os.path.join(
                TARGET_DIR,
                existing_file
            )

            if os.path.isfile(existing_file_path):
                os.remove(existing_file_path)

        # Deploy new model
        shutil.move(temp_path, final_path)

        return {
            "status": "success",
            "filename": file.filename
        }

    except Exception as e:

        return {
            "status": "failed",
            "error": str(e)
        }


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )