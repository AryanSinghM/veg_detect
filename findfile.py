import io
import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from ultralytics import YOLO
from pymongo import MongoClient
file = request.files['image']