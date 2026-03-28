# 📸 AI-Powered Face Recognition Attendance System

A high-performance, real-time attendance management system using state-of-the-art deep learning models for face detection and recognition.

## 🚀 Overview

This system leverages **YuNet** and **SFace** through OpenCV's high-speed DNN module to provide a seamless, non-intrusive attendance experience. It is designed to be efficient, accurate, and user-friendly, with automatic reporting directly to Excel.

### ✨ Key Features
- **Real-time Recognition**: Multi-face detection and matching in under 50ms per frame.
- **Smart Attendance**: Automatically prevents duplicate markings by checking the current day's logs.
- **Monthly Reporting**: Dynamically creates and manages Excel sheets for each month (e.g., "March 2026").
- **Persistent Storage**: Uses localized face embeddings (512D vectors) for fast matching without re-processing images.
- **Image Evidence**: Stores high-quality aligned face captures in the `images/` directory during registration.

---

## 🛠 Technology Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Computer Vision** | OpenCV (4.x) |
| **AI Models** | YuNet (Face Detection), SFace (Face Recognition) |
| **Data Engine** | Pandas, NumPy |
| **Storage** | OpenPyXL (Excel), Pickle (Embedded DB) |

---

## 📖 User Manual

### 1. ⚙️ Setup & Installation
Ensure you have Python installed, then clone the repository and install dependencies:

```bash
# Clone the project (if you haven't yet)
git clone https://github.com/hasham14fw/Face-Detection---Attendance-Systeme.git
cd Face-Detection---Attendance-Systeme

# Install required Python packages
pip install -r requirements.txt
```

### 2. 📝 Registering New Students
Before starting, you need to "teach" the system who to recognize.

1.  Start the registration mode:
    ```bash
    python main.py register
    ```
2.  Wait for the camera window to open. When you see a **green box** around the face, press the **'c'** key.
3.  Switch to your terminal and **type the student's name** when prompted.
4.  Press **'q'** on the camera window to exit when done.

### 3. 🕒 Starting Daily Attendance
To begin the live monitoring session (e.g., for a 15-minute window):

```bash
python main.py start --minutes 15
```

-   The system will display names of recognized students on the video feed.
-   **Status Messages**: "SUCCESS: Marked [Name] as Present" will appear in the console.
-   **Auto-Check**: If a student is already marked for today, the system gracefully ignores subsequent detections.

### 4. 📊 Viewing Reports
No need to manually generate reports! The system updates `Attendance.xlsx` in real-time.
-   Open **Attendance.xlsx** in the project folder.
-   Check the sheet corresponding to the current month (e.g., **March 2026**).
-   Each date is a column, and each registered student is a row.
-   Values: **'Present'** (Detected) or **'Absent'** (Registered but not seen).

---

## 📂 File Structure
- `main.py`: The heart of the application.
- `face_models.py`: AI model wrappers for YuNet & SFace.
- `student_db.py`: Efficient local face database management.
- `images/`: High-quality face captures of all registered students.
- `Attendance.xlsx`: Your final monthly attendance records.

---

## ⚖️ License
This project is open-source and intended for educational and administrative purposes.
