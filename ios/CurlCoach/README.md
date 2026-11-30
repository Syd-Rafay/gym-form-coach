# CurlCoach iOS app

This is a minimal device app that runs MediaPipe Tasks Pose Landmarker and the
verified CurlCore pipeline on live camera frames. It does not record or upload
video. The app buffers pose landmarks in memory and shows rep predictions when
you stop a session.

## Requirements

- Xcode with iOS 15+ SDK support.
- iPhone running iOS 15 or later. iPhone 8 on iOS 16.7.16 meets this OS floor.
- Apple Developer signing configured in Xcode to install on a physical device.
- The MediaPipe `pose_landmarker_heavy.task` asset copied to
  `ios/CurlCoach/CurlCoach/Resources/pose_landmarker_heavy.task`.

The model is intentionally ignored by Git. Before opening the project, run
`ios/CurlCoach/scripts/prepare_model.sh` from the repository root. It fetches
the official asset only if missing and checks its SHA-256. The LR export is
bundled from `docs/evidence/ios_probe/lr_model_export.json`.

## Build and run

1. Open `ios/CurlCoach/CurlCoach.xcodeproj` in Xcode.
2. Select the `CurlCoach` scheme, change the sample bundle identifier to one
   unique to your developer team, and select that team under Signing.
3. Connect and select the iPhone 8, then Build and Run.
4. Tap **Start**. On the first run, grant camera access and tap **Start** again.
   Perform curls in view, then tap **Stop** to run filtering, per-rep features,
   and LR inference locally.

The project uses the local `ios/CurlCore` Swift package and MediaPipe Tasks
Vision 1.2.3. The app currently needs a full Xcode installation; this machine
has only Command Line Tools selected, so an iOS build, signing, and device
installation have not been verified here.

## Model handling

The pose task asset is external to Git because it is a large generated model
bundle. `pose_landmarker_heavy.task` SHA-256 expected by this project:

`64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b`

End-to-end CurlCore parity was verified using the saved `proper_curls` and
`swing1` landmark streams. This Mac has Command Line Tools selected rather
than full Xcode, so the iOS app build, signing and installation have not yet
been verified.
