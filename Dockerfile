# Use an official Python runtime as the base image
FROM python:3.10.8

# Set the working directory in the container to /app
WORKDIR /app

# Update package lists and install necessary dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libhdf5-serial-dev \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements.txt alone to leverage Docker cache
COPY ./requirements.txt /app/

# Upgrade pip and install Python dependencies
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install aural-features

# I do not know why aural-features is here and not in the requirements... We should consider removing support for it

# Copy the content of the local src directory to the working directory
COPY ./ketos/ /app/ketos/
COPY ./setup.py /app/

# Install the Ketos package
RUN python setup.py sdist && \
    pip install dist/ketos-2.7.0.tar.gz
