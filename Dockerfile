# Use an official Python runtime as a parent image
FROM python:3.12-slim

# Set the working directory in the container
WORKDIR /usr/src/app

# Copy the dependency file and install Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the trained model, feature list, and the application code
# These files must exist in your current working directory!
COPY final_model.joblib ./
COPY model_features.joblib ./
COPY app.py ./

# Define the command to run the application using Gunicorn (a production web server)
# Gunicorn is needed because the Flask app.run() is only for local testing.
CMD ["gunicorn", "--bind", "0.0.0.0:80", "app:app"]
