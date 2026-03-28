import cv2 as cv
import numpy as np
import argparse
import sys
import os
import time
import pandas as pd
from datetime import datetime

from face_models import YuNet, SFace
from student_db import StudentDB

# Basic project configuration
ATTENDANCE_FILE = "Attendance.xlsx"
IMAGES_DIR = "images"
YUNET_PATH = os.path.join("face_detection_yunet", "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join("face_recognition_sface", "face_recognition_sface_2021dec.onnx")

def visualize(image, results, fps=None, matches=None):
    """Draws bounding boxes and labels on the image for display."""
    output = image.copy()
    
    # Display FPS in the top-left corner
    if fps:
        cv.putText(output, f'FPS: {fps:.2f}', (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    if results is not None:
        for idx, det in enumerate(results):
            # Coordinates for the face bounding box
            bbox = det[0:4].astype(np.int32)
            cv.rectangle(output, (bbox[0], bbox[1]), (bbox[0]+bbox[2], bbox[1]+bbox[3]), (0, 255, 0), 2)
            
            # Determine the label (Name and confidence score)
            name_text = "Unknown"
            if matches and idx < len(matches):
                if matches[idx][0]:
                    name_text = f"{matches[idx][0]} ({matches[idx][1]:.2f})"
            
            # Place the label just above the bounding box
            cv.putText(output, name_text, (bbox[0], bbox[1]-5), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return output

def register_mode():
    """Allows users to capture their photo and register their name in the system."""
    db = StudentDB()
    
    # Setup our AI models
    detector = YuNet(modelPath=YUNET_PATH, inputSize=[320, 320])
    recognizer = SFace(modelPath=SFACE_PATH)
    
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Error: I couldn't open the camera. Make sure it's plugged in!")
        return

    # Match the detector resolution to the camera feed
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    detector.setInputSize([w, h])
    
    print("\n" + "="*50)
    print("WELCOME TO REGISTRATION")
    print("1. Stand still until you see a green box.")
    print("2. Press 'c' to capture your photo.")
    print("3. Press 'q' to finish and exit.")
    print("="*50 + "\n")

    while True:
        hasFrame, frame = cap.read()
        if not hasFrame:
            break
            
        faces = detector.infer(frame)
        vis_frame = visualize(frame, faces)
        cv.imshow("Registration - High Quality Face Capture", vis_frame)
        
        key = cv.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('c'):
            if faces is not None and len(faces) > 0:
                face = faces[0] 
                
                # Get the aligned face image and compute its feature vector
                face_align = recognizer.alignCrop(frame, face)
                feature = recognizer.feature(face_align)
                
                print("Face captured! Now look at your terminal.")
                name = input("Please enter the student's name: ")
                
                if name.strip():
                    name = name.strip()
                    # Save a reference image for visual proof
                    image_filename = f"{name}_{int(time.time())}.jpg"
                    image_path = os.path.join(IMAGES_DIR, image_filename)
                    
                    if not os.path.exists(IMAGES_DIR):
                        os.makedirs(IMAGES_DIR)
                    cv.imwrite(image_path, face_align)
                    
                    db.add_student(name, feature, image_path)
                    print(f"Awesome! Registered {name}.")
                else:
                    print("Registration cancelled because you didn't provide a name.")
            else:
                print("Wait! I don't see a face. Try adjusting your position.")
                
    cap.release()
    cv.destroyAllWindows()

def get_attendance_sheet_name():
    """Returns the month and year for the Excel sheet naming."""
    return datetime.now().strftime("%B %Y")

def get_today_str():
    """Returns today's date in YYYY-MM-DD format."""
    return datetime.now().strftime("%Y-%m-%d")

def update_attendance_excel(present_names):
    """
    Maintains the Attendance.xlsx file. It appends new data to existing sheets
    or creates new ones as months change.
    """
    sheet_name = get_attendance_sheet_name()
    today = get_today_str()
    db = StudentDB()
    all_names = db.get_student_names()
    
    # Check if the file already exists to decide if we read or start fresh
    if os.path.exists(ATTENDANCE_FILE):
        try:
            with pd.ExcelFile(ATTENDANCE_FILE) as xls:
                if sheet_name in xls.sheet_names:
                    df = pd.read_excel(xls, sheet_name=sheet_name, index_col=0)
                else:
                    df = pd.DataFrame(index=all_names)
        except Exception:
            df = pd.DataFrame(index=all_names)
    else:
        df = pd.DataFrame(index=all_names)

    # Make sure every registered student has a row in the sheet
    for name in all_names:
        if name not in df.index:
            df.loc[name] = None
    
    # Add today's column if it's the first time running today
    if today not in df.columns:
        df[today] = "Absent"
    
    # Mark the students who were detected in this session
    for name in present_names:
        if name in df.index:
            df.at[name, today] = "Present"

    # Write the updated dataframe back to Excel
    try:
        if os.path.exists(ATTENDANCE_FILE):
            with pd.ExcelWriter(ATTENDANCE_FILE, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                df.to_excel(writer, sheet_name=sheet_name)
        else:
            with pd.ExcelWriter(ATTENDANCE_FILE, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name=sheet_name)
        print(f"Log updated: Attendance for {len(present_names)} student(s) saved.")
    except Exception as e:
        print(f"Uh oh, I couldn't save to Excel: {e}")

def attendance_mode(duration_minutes):
    """
    Runs the live attendance tracking. It recognizes faces in real-time
    and marks them in the Excel file at the end of the session.
    """
    db = StudentDB()
    all_students = set(db.get_student_names())
    
    if not all_students:
        print("Wait! You haven't registered anyone yet. Run the 'register' mode first.")
        return

    # Let's see who's already been marked present today so we don't ask again
    sheet_name = get_attendance_sheet_name()
    today = get_today_str()
    already_present = set()
    
    if os.path.exists(ATTENDANCE_FILE):
        try:
            with pd.ExcelFile(ATTENDANCE_FILE) as xls:
                if sheet_name in xls.sheet_names:
                    df = pd.read_excel(xls, sheet_name=sheet_name, index_col=0)
                    if today in df.columns:
                        already_present = set(df[df[today] == "Present"].index.tolist())
        except:
            pass
            
    present_students = already_present.copy()
    
    detector = YuNet(modelPath=YUNET_PATH, inputSize=[320, 320])
    recognizer = SFace(modelPath=SFACE_PATH)
    
    cap = cv.VideoCapture(0)
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    detector.setInputSize([w, h])
    
    end_time = time.time() + (duration_minutes * 60)
    tm = cv.TickMeter()
    
    print("\n" + "="*50)
    print(f"ATTENDANCE SESSION START ({duration_minutes} min)")
    if already_present:
        print(f"Already marked today: {', '.join(already_present)}")
    print("Press 'q' to stop immediately.")
    print("="*50 + "\n")
    
    while time.time() < end_time:
        hasFrame, frame = cap.read()
        if not hasFrame:
            break
            
        tm.start()
        faces = detector.infer(frame)
        tm.stop()
        
        matches = []
        if faces is not None:
            for face in faces:
                # Recognition pipeline: Align -> Feature extraction -> Database matching
                face_align = recognizer.alignCrop(frame, face)
                feature = recognizer.feature(face_align)
                match_result = db.match_face(feature, recognizer)
                matches.append(match_result)
                
                if match_result[0]: 
                    name = match_result[0]
                    if name not in present_students:
                        print(f"SUCCESS: Marked {name} as Present.")
                        present_students.add(name)
        
        # Display the live feed with tracking info
        vis_frame = visualize(frame, faces, fps=tm.getFPS(), matches=matches)
        
        remaining = int(end_time - time.time())
        cv.putText(vis_frame, f"Time Remaining: {remaining}s", (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv.putText(vis_frame, f"Present: {len(present_students)}/{len(all_students)}", (10, 80), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv.imshow("Live Attendance Tracking", vis_frame)
        tm.reset()
        
        if cv.waitKey(1) == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()
    
    # Finalize the Excel data for any new students identified
    newly_marked = present_students - already_present
    if newly_marked:
        update_attendance_excel(present_students)
    else:
        print("All done! No new attendance marks needed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Face Recognition Attendance System")
    parser.add_argument("mode", choices=["register", "start"], help="Choose 'register' to add students or 'start' for attendance mode.")
    parser.add_argument("--minutes", type=int, default=1, help="Duration for the attendance session (default: 1 min).")
    args = parser.parse_args()
    
    # Crucial check for the AI brains
    if not os.path.exists(YUNET_PATH) or not os.path.exists(SFACE_PATH):
        print("Fatal Error: The model files are missing from 'face_detection_yunet' or 'face_recognition_sface'.")
        sys.exit(1)
        
    if args.mode == "register":
        register_mode()
    elif args.mode == "start":
        attendance_mode(args.minutes)
