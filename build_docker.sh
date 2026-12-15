#!/bin/bash
# docker login `docker login --username meridiancfi`

# Variables
REPO_NAME="meridiancfi"
IMAGE_NAME="ketos"
TAG="2.7.0"
FULL_IMAGE_NAME="${REPO_NAME}/${IMAGE_NAME}:${TAG}"
TEST_COMMAND="pytest --doctest-modules ketos/"  # Your pytest command

# Build the Docker image
echo "Building Docker image..."
if ! docker build -t $FULL_IMAGE_NAME .; then
    echo "Docker build failed!"
    exit 1
fi

# Execute the tests inside the container using pytest
echo "Executing tests inside the container..."
if ! docker run --rm $FULL_IMAGE_NAME $TEST_COMMAND; then
    echo "Tests failed inside the Docker container!"
    exit 1
fi

echo "All tests passed successfully!"

# Ask the user if they want to upload
read -p "Do you want to push the image to the Docker repository? (yes/no): " answer

case $answer in
    [Yy]* ) 
        # Check if user is logged in to Docker
        if ! docker info | grep -q Username; then
            echo "Please login to Docker first with: docker login --username YOUR_USERNAME"
            exit 1
        fi

        # Push the Docker image
        echo "Pushing image to Docker repository..."
        if ! docker push $FULL_IMAGE_NAME; then
            echo "Image push failed!"
            exit 1
        fi
        echo "Image pushed successfully!"
        ;;
    [Nn]* ) 
        echo "Aborted image push."
        ;;
    * ) 
        echo "Please answer yes or no."
        ;;
esac

echo "Done!"
