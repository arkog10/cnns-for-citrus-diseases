# Program to detect citrus disease on the spot real-time.
# Author: Arko Ghosh

# Import opencv, sklearn, tensorflow libraries
import cv2
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
import numpy as np
import picamera

# Import system libraries
import os
import time
from datetime import datetime
import subprocess
import pickle

# Import GPS libraries
from gps import *

modelSaveDir='citrus_disease_model'

# Function to load model
def loadModel():
    model = tf.keras.models.load_model(modelSaveDir)
    return model

# Function to load label encoder
def loadLabelEncoder():
    pklFile = open(os.path.join(modelSaveDir,'citrus_disease_label_encoder.pkl'), 'rb')
    labelEncoder = pickle.load(pklFile)
    pklFile.close()
    return labelEncoder

# Function to capture images at given point of time
def captureImage(imageDir):
    now = datetime.now()
    currentTime = now.strftime("%m%d%Y_%H%M%S_%f")
    imageFileName = "image_" + currentTime + ".jpg"
    imagePath = os.path.join(imageDir, imageFileName)
    subprocess.Popen("sudo fswebcam -q " + imagePath, shell=True).communicate()
    return imagePath

def captureImagePiCam(imageDir):
    now = datetime.now()
    currentTime = now.strftime("%m%d%Y_%H%M%S_%f")
    imageFileName = "image_" + currentTime + ".jpg"
    imagePath = os.path.join(imageDir, imageFileName)
    # initialize camera
    camera = picamera.PiCamera()
    # set resolution
    camera.resolution = '1280x720'
    # wait for 2 s
    time.sleep(0.5)
    # capture image and save in the image.jpg file
    camera.capture(imagePath)
    # stop preview
    camera.stop_preview()
    # close camera to release resources
    camera.close()
    return imagePath


# Function to preprocess image. Size of the image is made consistent with image size used during training
# Also BGR values is changed such that the values are between 0 and 1
def preprocessImage(imagePath):
    imgSize=150
    img = cv2.imread(imagePath,cv2.IMREAD_COLOR)
    img = cv2.resize(img, (imgSize,imgSize))
    imgPreprocessed = img/255.0
    # expand dim
    imgPreprocessed = imgPreprocessed[np.newaxis, :]
    return imgPreprocessed

# Function to predict the disease of the image
def predict(model, labelEncoder, imgPreprocessed):
    prediction = model.predict(imgPreprocessed)
    diseaseClassEncoded = np.argmax(prediction[0])
    diseaseClass = labelEncoder.inverse_transform([diseaseClassEncoded])[0]
    # Find the highest probability which indicates the probability of the predicted class
    predictionProbability = np.max(prediction[0])
    return diseaseClass, predictionProbability


# Function to capture location of the citrus tree infected with disease
def captureLocation(gpsd):
    MAX_RETRY_COUNT = 10
    gpsReading = gpsd.next()
    retryCount = 0

    while( gpsReading['class'] != 'TPV' and retryCount < MAX_RETRY_COUNT):
        gpsReading = gpsd.next()
        retryCount = retryCount + 1
 
    latitude = getattr(gpsReading, 'lat', "Unknown")
    longitude = getattr(gpsReading, 'lon', "Unknown")
    altitude = getattr(gpsReading, 'alt', "Unknown")
    return latitude, longitude, altitude


# Function to store the prediction results
def storePrediction(file, imagePath, diseaseClass, probability, latitude, longitude, altitude):
    file.write(imagePath + ","  + diseaseClass + "," + str(probability) + "," + str(latitude) + "," + str(longitude) + "," + str(altitude) + "\n")
    file.flush()

# Main function
def main():
    now = datetime.now()
    startTime = now.strftime("%m%d%Y_%H%M%S_%f")

    # Create the output file
    outputFilename = 'PredictionInfo_' + startTime + '.csv'
    outputFile = open(os.path.join("results", outputFilename), "w")
    outputFile.write("Image Path, Disease Class, Prediction Probability, Latitude, Longitude, Altitude\n")
    outputFile.flush()


    # Create the image dir
    imageDir = os.path.join('images', startTime)
    os.mkdir(imageDir)
    
    # Load model
    model = loadModel()

    # Load label encoder
    labelEncoder = loadLabelEncoder()

    # Initialize the GPS deamon
    gpsd = gps(mode=WATCH_ENABLE|WATCH_NEWSTYLE)
    time.sleep(5)

    sys.stdout.write("System is ready.....\n")
    sys.stdout.flush()

    while True:
        # Capture image
        imagePath = captureImage(imageDir)

        # Preprocess the image
        imgPreprocessed = preprocessImage(imagePath)

        # Predict whether the leaves in the captured image is healthy or infected with HLB
        diseaseClass, predictionProbability = predict(model, labelEncoder, imgPreprocessed)

        # If the leaves in the image are not healthy
        if(diseaseClass != "healthy"):
            # Capture location of the infected citrus tree using GPS
            latitude, longitude, altitude = captureLocation(gpsd)

            # Store the information to grower to review later
            storePrediction(outputFile, imagePath, diseaseClass, predictionProbability, latitude, longitude, altitude)

        # Sleep before capturing image again
        time.sleep(1)
        
    # Clean up
    outputFile.close()  

main()
