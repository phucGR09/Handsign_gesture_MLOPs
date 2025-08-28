import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import boto3
from botocore.config import Config
from dotenv import load_dotenv

load_dotenv()  # đọc .env

S3_ENDPOINT = os.getenv("MINIO_ENDPOINT")            # http://localhost:9000
AWS_REGION  = os.getenv("AWS_REGION", "us-east-1")
BUCKET      = os.getenv("S3_BUCKET", "handsign-dvc")

session = boto3.session.Session(
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=AWS_REGION
)
s3 = session.client(
    "s3",
    endpoint_url=S3_ENDPOINT,         # MinIO cần endpoint; AWS S3 thì bỏ dòng này
    config=Config(signature_version="s3v4")
)

app = Flask(__name__)
CORS(app)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/presign-upload")
def presign_upload():
    payload = request.get_json() or {}
    key = payload.get("key")  # ví dụ "datasets/yolo-v1/uploads/sample.jpg"
    content_type = payload.get("content_type","application/octet-stream")
    if not key:
        return {"error":"key required"}, 400
    url = s3.generate_presigned_url(
        ClientMethod="put_object",
        Params={"Bucket": BUCKET, "Key": key, "ContentType": content_type},
        ExpiresIn=900  # 15 phút
    )
    return jsonify({"url": url})

@app.post("/presign-download")
def presign_download():
    payload = request.get_json() or {}
    key = payload.get("key")
    if not key:
        return {"error":"key required"}, 400
    url = s3.generate_presigned_url(
        ClientMethod="get_object",
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=900
    )
    return jsonify({"url": url})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
