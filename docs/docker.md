# Run Gym Form Coach with Docker

Docker packages the web app, its Python dependencies, the classifier files, and
the MediaPipe heavy pose model in one Linux/AMD64 image. The container runs the
FastAPI backend and serves the React website on port `8000`. You do not need
Python, Node.js, or an internet connection on the computer that runs the
exported image.

The image pins the computer-vision and classifier versions already recorded in
[`requirements.txt`](../requirements.txt):

```text
mediapipe==0.10.21
scikit-learn==1.9.0
numpy==1.26.4
joblib==1.6.0
```

## On the computer that builds the image

Install and start Docker Desktop, then open a terminal in the project folder
(the folder containing `Dockerfile`).

Build the image on macOS/Linux:

```sh
docker build --platform linux/amd64 -t gym-form-coach:latest .
```

In Windows PowerShell, use the same command:

```powershell
docker build --platform linux/amd64 -t gym-form-coach:latest .
```

The build downloads the MediaPipe heavy pose model. Internet access is needed
while building, but not when running the completed image.

Save the image to a portable archive. On macOS/Linux:

```sh
docker save -o gym-form-coach.tar gym-form-coach:latest
```

In Windows PowerShell:

```powershell
docker save --output .\gym-form-coach.tar gym-form-coach:latest
```

Copy `gym-form-coach.tar` to the other computer using a USB drive or another
method you trust. The archive can be large.

## On the other computer

Install and start Docker Desktop, open a terminal in the folder containing
`gym-form-coach.tar`, and load the image. On macOS/Linux:

```sh
docker load -i gym-form-coach.tar
```

In Windows PowerShell:

```powershell
docker load --input .\gym-form-coach.tar
```

Start the app on macOS/Linux:

```sh
docker run -d \
  --name gym-form-coach \
  -p 127.0.0.1:8000:8000 \
  --mount type=volume,source=gym-form-coach-runs,target=/app/data/app_runs \
  gym-form-coach:latest
```

In Windows PowerShell, run the same command on one line:

```powershell
docker run --detach --name gym-form-coach --publish 127.0.0.1:8000:8000 --mount "type=volume,source=gym-form-coach-runs,target=/app/data/app_runs" gym-form-coach:latest
```

Open <http://127.0.0.1:8000> in a browser. The port is bound to this computer
only. Uploaded videos and CSVs are analyzed inside the container. Analysis
history is saved in the named Docker volume `gym-form-coach-runs`, so it
remains available after the container is stopped or replaced.

Useful commands:

```sh
docker stop gym-form-coach
docker start gym-form-coach
docker logs gym-form-coach
```

The same commands work in Windows PowerShell:

```powershell
docker stop gym-form-coach
docker start gym-form-coach
docker logs gym-form-coach
```

The `--platform linux/amd64` build is intended for 64-bit Intel/AMD computers.
On an ARM computer, Docker may run it with emulation, which can be slower.

Video analysis can produce different features and predictions from the same
video on macOS and in the container. In one compared clip, 1 of 20 predictions
differed. The cause has not been verified.
