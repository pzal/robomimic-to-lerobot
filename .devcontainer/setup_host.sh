#!/usr/bin/env bash

if [ ! -f ".env" ]; then
    echo "INCORRECT SETUP: .env file does not exist. Create it based on .env.template."
    exit 1
fi

# Ensure that what we are mounting exists
mkdir -p ${HOME}/.cache/huggingface

USER_ID=$(id -u)
GROUP_ID=$(id -g)
RENDER_GID=$(stat -c '%g' /dev/dri/renderD* 2>/dev/null | head -1)

# Generate docker-compose.yml from template
USER_ID=$USER_ID GROUP_ID=$GROUP_ID RENDER_GID=$RENDER_GID envsubst < .devcontainer/docker-compose.template.yml > .devcontainer/docker-compose.yml

# Append GPU deploy section if GPU is available
if command -v nvidia-smi &> /dev/null && nvidia-smi -L &> /dev/null; then
  echo "GPU detected. Adding GPU deploy configuration."
  cat >> .devcontainer/docker-compose.yml << 'EOF'
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [all]
EOF
else
  echo "No GPU detected. Skipping GPU configuration."
fi
