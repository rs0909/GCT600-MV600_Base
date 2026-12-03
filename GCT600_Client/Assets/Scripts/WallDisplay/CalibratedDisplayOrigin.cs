using System;
using System.IO;
using UnityEngine;

// Places the Quest reference space in this scene from the photo booth's webcam calibration
// (GCT600_Server/photobooth/camera.json, written by `python -m photobooth.calibrate_pose`).
//
// camera.json holds where the real webcam is in the Quest reference space. This component puts the
// reference space so that the webcam lands on `webcam` (the scene's webcam spot, e.g. WebcamOrigin,
// forward pointing into the room) and the reference floor (y = 0) lands on webcam's height (the floor).
// Only the yaw is used, so the floor stays level.
//
// At Start it creates "QuestReferenceOrigin" and moves every receiver whose displayOrigin is `webcam`
// (MetaAvatarReceiver, HeadPoseReceiver, PhotoPoseReceiver) onto it. CameraToHeadLine keeps the webcam.
// camera.json is re-read when it changes, so a new calibration applies without restarting Play.
// Without a calibrated camera.json nothing changes.
public sealed class CalibratedDisplayOrigin : MonoBehaviour
{
    [Tooltip("The scene's webcam spot on the floor, forward into the room (WebcamOrigin). Empty: this object.")]
    public Transform webcam;
    [Tooltip("camera.json; a relative path starts at the Unity project folder.")]
    public string cameraFile = BoothCameraFile.DefaultPath;
    [Tooltip("Move receivers whose displayOrigin is the webcam onto the calibrated origin at Start.")]
    public bool retargetReceivers = true;
    [Tooltip("Seconds between checks for a changed camera.json.")]
    public float reloadInterval = 1f;

    [Header("Read only")]
    public Transform origin;
    public bool calibrated;
    public string status = "";

    DateTime loadedWriteTime;
    float nextCheck;

    void Awake()
    {
        if (webcam == null) webcam = transform;
        origin = new GameObject("QuestReferenceOrigin").transform;
        origin.SetParent(webcam.parent, false);
        origin.SetPositionAndRotation(webcam.position, webcam.rotation); // uncalibrated: same as before
    }

    void Start()
    {
        Reload();
        if (retargetReceivers) Retarget();
    }

    void Update()
    {
        if (Time.unscaledTime < nextCheck) return;
        nextCheck = Time.unscaledTime + reloadInterval;
        string path = BoothCameraFile.FullPath(cameraFile);
        if (File.Exists(path) && File.GetLastWriteTimeUtc(path) != loadedWriteTime) Reload();
    }

    void Retarget()
    {
        int moved = 0;
        foreach (var r in FindObjectsByType<MetaAvatarReceiver>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (r.displayOrigin == webcam) { r.displayOrigin = origin; moved++; }
        foreach (var r in FindObjectsByType<HeadPoseReceiver>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (r.displayOrigin == webcam) { r.displayOrigin = origin; moved++; }
        foreach (var r in FindObjectsByType<PhotoPoseReceiver>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (r.displayOrigin == webcam) { r.displayOrigin = origin; moved++; }
        Debug.Log($"[CalibratedDisplayOrigin] {moved} receiver(s) now use {origin.name}.", this);
    }

    void Reload()
    {
        string path = BoothCameraFile.FullPath(cameraFile);
        if (File.Exists(path)) loadedWriteTime = File.GetLastWriteTimeUtc(path);
        if (!BoothCameraFile.TryLoad(cameraFile, out var cam, out string error))
        {
            Fail(error + " Using the webcam spot as the origin.");
            return;
        }
        Vector3 camForward = cam.FlatForward;
        Vector3 sceneForward = Vector3.ProjectOnPlane(webcam.forward, Vector3.up);
        if (camForward.sqrMagnitude < 1e-6f || sceneForward.sqrMagnitude < 1e-6f)
        {
            Fail("The webcam looks straight up or down; its yaw is undefined.");
            return;
        }

        // Turn the reference space so the webcam's view direction matches the scene's, then shift it so the
        // webcam sits above the scene's webcam spot; the reference floor goes to the spot's height.
        Quaternion yaw = Quaternion.Euler(0f, Vector3.SignedAngle(camForward, sceneForward, Vector3.up), 0f);
        Vector3 spot = webcam.position;
        Vector3 shift = yaw * new Vector3(cam.position.x, 0f, cam.position.z);
        origin.SetPositionAndRotation(new Vector3(spot.x - shift.x, spot.y, spot.z - shift.z), yaw);
        calibrated = true;
        status = $"webcam at {cam.position} (reference), {cam.position.y:F2} m high, rms {cam.rmsPx:F1} px";
        Debug.Log($"[CalibratedDisplayOrigin] {status}", this);
    }

    void Fail(string message)
    {
        calibrated = false;
        status = message;
        Debug.LogWarning($"[CalibratedDisplayOrigin] {message}", this);
    }
}
