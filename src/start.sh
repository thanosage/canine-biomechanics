#!/bin/bash

echo ""
echo "🐕 =================================="
echo "   CANINE BIOMECHANICS LAB"
echo "   Pre-amputation gait analysis"
echo "=================================="
echo ""

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate canine-biomechanics

# Go to project
cd ~/canine-biomechanics

# Check .env
if [ ! -f .env ]; then
    echo "⚠️  .env file missing — creating from example"
    echo "OPENAI_API_KEY=your_key_here" > .env
    echo "Please add your OpenAI API key to .env"
fi

# Install any missing packages silently
pip install -q opencv-python open3d streamlit plotly openai python-dotenv modal numpy scipy Pillow tqdm SQLAlchemy pandas matplotlib scikit-learn imageio imageio-ffmpeg aiohttp aiofiles psycopg2-binary 2>/dev/null

# Init database and ingest
echo "📥 Running ingest..."
python src/ingest.py

echo ""
echo "🚀 Starting dashboard on http://localhost:8501"
echo ""

# Launch dashboard
streamlit run src/dashboard.py --server.port 8501 --server.headless false
