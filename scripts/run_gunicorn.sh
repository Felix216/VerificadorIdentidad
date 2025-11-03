#!/bin/bash

# Navigate to the API directory
cd "$(dirname "$0")/../api"

# Load environment variables from .env file in the parent directory
if [ -f ../.env ]; then
    export $(cat ../.env | sed 's/#.*//g' | xargs)
fi

# Set a default port if not specified
PORT=${PORT:-5000}

echo "Starting Gunicorn server on port $PORT..."

# Run Gunicorn
# -w 2: two worker processes (a good starting point)
# -b 0.0.0.0:$PORT: bind to all network interfaces on the specified port
# --timeout 60: seconds to wait for a worker to respond
# app:app: look for the 'app' object in the 'app.py' module
gunicorn -w 2 -b 0.0.0.0:$PORT --timeout 60 app:app