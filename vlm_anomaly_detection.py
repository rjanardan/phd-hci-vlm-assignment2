import os
import re
from PIL import Image, ImageDraw, ImageFont
from transformers import BlipProcessor, BlipForQuestionAnswering

def create_dummy_image(image_path):
    # Creates an 800x600 dummy dashboard image with a red status bar
    print(f"Creating dummy test image at {image_path}...")
    img = Image.new('RGB', (800, 600), color=(240, 240, 240))
    d = ImageDraw.Draw(img)
    
    # Draw a RED status bar at the top representing a critical alert
    d.rectangle([(0, 0), (800, 50)], fill=(255, 0, 0))
    
    # Add text
    d.text((10, 15), "CRITICAL ALERT: System Failure Detected", fill=(255, 255, 255))
    d.text((10, 100), "Dashboard Charts Data...", fill=(0, 0, 0))
    
    img.save(image_path)
    print("Dummy image created successfully.")

def detect_anomaly(image_path):
    print(f"\nLoading Vision-Language Model to analyze {image_path}...")
    print("Note: This might take a moment to download the model on the first run.")
    
    # Using BLIP for Visual Question Answering directly
    processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
    
    image = Image.open(image_path).convert('RGB')
    
    # We ask the VLM specific questions to detect visual anomalies
    # A red status bar often indicates an error in dashboard UIs.
    questions = [
        "Is there a red status bar in this image?",
        "What color is the bar at the top of the image?",
    ]
    
    anomalies_detected = []
    print("\nAnalyzing image...")
    for q in questions:
        inputs = processor(image, q, return_tensors="pt")
        out = model.generate(**inputs)
        answer = processor.decode(out[0], skip_special_tokens=True).strip().lower()
        
        print(f" -> Q: {q} \n -> A: {answer}")
        
        # Simple heuristic: if the VLM says 'yes' to a red bar, or identifies it as 'red'
        if answer == 'yes' or 'red' in answer:
            anomalies_detected.append(q)
            
    return len(anomalies_detected) > 0

def parse_logs(log_file_path):
    print(f"\nReading logs from {log_file_path}...")
    with open(log_file_path, 'r') as f:
        logs = f.readlines()
        
    error_logs = []
    # Identify error patterns in logs using regex
    error_pattern = re.compile(r"ERROR|CRITICAL|FATAL", re.IGNORECASE)
    for line in logs:
        if error_pattern.search(line):
            error_logs.append(line.strip())
            
    return error_logs

def correlate_anomaly_and_logs(image_path, log_file_path):
    print("="*50)
    print(" VLM Screen Understanding & Log Correlation")
    print("="*50)
    
    # Check if visual anomaly exists
    has_anomaly = detect_anomaly(image_path)
    
    if has_anomaly:
        print("\n[ALERT] Anomaly detected on the dashboard screen!")
        print("Correlating with text-based log data...")
        error_logs = parse_logs(log_file_path)
        
        if error_logs:
            print("\n--- Correlation Results ---")
            print("The visual anomaly correlates with the following log entries:")
            for log in error_logs:
                print(f"  System Log -> {log}")
            print("\nConclusion: The red status bar on the dashboard accurately reflects the server errors found in the logs.")
        else:
            print("No critical error logs found around the time of the visual anomaly. Could be a UI glitch or unlogged error.")
    else:
        print("\n[OK] No visual anomalies detected on the dashboard.")

if __name__ == "__main__":
    IMAGE_PATH = "dashboard_screenshot.jpg"
    LOG_PATH = "server_logs.txt"
    
    # Setup test environment if missing
    if not os.path.exists(IMAGE_PATH):
        create_dummy_image(IMAGE_PATH)
        
    if not os.path.exists(LOG_PATH):
        print(f"Missing {LOG_PATH}, please ensure the text log file is present.")
    else:
        correlate_anomaly_and_logs(IMAGE_PATH, LOG_PATH)
