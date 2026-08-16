# Include base image
FROM docker.io/pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

# Define working directory
WORKDIR /workspace/

# Set timezone
ENV TZ=Asia/Tokyo
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Install Python dependencies (base image already has torch/cuda, pip will skip them)
ADD requirements.txt ./
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

# Add necessary files
ADD inference_util.py server.py crypto_util.py config.py config.yaml ./

# Run server
CMD [ "python", "-u", "./server.py" ]
