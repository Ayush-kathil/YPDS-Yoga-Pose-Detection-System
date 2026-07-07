# YPDS - Yoga Pose Detection System

AI-powered real-time yoga pose detection with instant feedback. Perfect your
form with 95% accuracy tracking.

![YPDS](https://img.shields.io/badge/YPDS-Yoga%20Pose%20Detection-6366f1?style=for-the-badge)

## 🧘 Features & Technical Highlights

- **Real-time Pose Detection** - Uses MediaPipe for accurate body tracking
- **95% Accuracy** - Advanced AI scoring system
- **5 Yoga Poses** - Downward Dog, Goddess, Plank, Tree, Warrior II
- **Instant Feedback** - Get real-time corrections to improve your form
- **Session Tracking** - Track your best scores and session time
- **Reference Images** - See the target pose while practicing

### Key Technical Achievements
- Stabilized live video skeletal tracking by implementing Exponential Moving Average (EMA) filters via OpenCV and MediaPipe.
- Classified postures with 95% accuracy by extracting joint angles to train a Scikit-Learn Random Forest model.
- Delivered zero-latency visual feedback without UI freezing by architecting a multi-threaded CustomTkinter desktop application.

## 🛠️ Tech Stack

### Frontend

- **Next.js 15** - React framework with App Router
- **Tailwind CSS** - Modern styling with custom dark theme
- **Framer Motion** - Smooth animations
- **MediaPipe** - Client-side pose detection

### Backend

- **Django** - Python REST API framework
- **Django REST Framework** - API endpoints
- **Gunicorn** - Production WSGI server

## 🚀 Quick Start

### Frontend (Vercel Deployment)

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000)

### Backend (Render Deployment)

```bash
cd backend
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

API available at [http://localhost:8000/api/](http://localhost:8000/api/)

## 📁 Project Structure

```
YPDS/
├── frontend/                 # Next.js frontend
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx      # Landing page
│   │   │   ├── practice/     # Pose detection page
│   │   │   └── globals.css   # Theme & styles
│   │   └── lib/
│   │       └── poses.ts      # Pose data & scoring
│   └── package.json
│
├── backend/                  # Django API
│   ├── yoga_api/
│   │   ├── settings.py
│   │   ├── views.py          # API endpoints
│   │   └── urls.py
│   ├── manage.py
│   └── requirements.txt
│
├── application/              # Original CSV data
│   └── yoga_poses.csv
│
├── archive/                  # Archived desktop app
│   └── yoga_app.py
│
└── README.md
```

## 🌐 Deployment

### Frontend → Vercel

1. Push to GitHub
2. Connect repo to Vercel
3. Set root directory to `frontend`
4. Deploy

### Backend → Render

1. Create new Web Service on Render
2. Connect repo, set root to `backend`
3. Build: `pip install -r requirements.txt`
4. Start: `gunicorn yoga_api.wsgi:application`

## 📡 API Endpoints

| Endpoint           | Method | Description     |
| ------------------ | ------ | --------------- |
| `/api/`            | GET    | API root        |
| `/api/poses/`      | GET    | List all poses  |
| `/api/poses/{id}/` | GET    | Get single pose |
| `/api/health/`     | GET    | Health check    |

## 🎯 Supported Poses

| Pose         | Icon | Description              |
| ------------ | ---- | ------------------------ |
| Downward Dog | 🐕   | Inverted V-shape         |
| Goddess      | 👸   | Wide stance, bent knees  |
| Plank        | 💪   | Straight body hold       |
| Tree         | 🌳   | Single-leg balance       |
| Warrior II   | ⚔️   | Lunge with extended arms |

## 👨‍💻 Developer

**Ayush Gupta**

---

© 2026 YPDS - Yoga Pose Detection System
