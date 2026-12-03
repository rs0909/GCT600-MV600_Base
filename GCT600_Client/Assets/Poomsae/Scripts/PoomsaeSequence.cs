using System;
using System.Collections.Generic;
using UnityEngine;

// The poses a session asks for, picked from one poomsae clip. Each shot of the four-cut is one key pose.
// Built and kept up to date by Tools > Poomsae (Editor): it measures each pose's facing and renders its card.
[CreateAssetMenu(menuName = "Poomsae/Sequence", fileName = "PoomsaeSequence")]
public sealed class PoomsaeSequence : ScriptableObject
{
    public AnimationClip clip;
    public List<KeyPose> poses = new List<KeyPose>();

    public enum Mode
    {
        /// <summary>A stance or strike the visitor holds: the ghost moves into it, then stays there.</summary>
        Hold,
        /// <summary>A kick or other fast move: the ghost repeats the motion and the shot is its peak.</summary>
        Peak,
    }

    [Serializable]
    public sealed class KeyPose
    {
        [Tooltip("Shown on the wall card, e.g. 앞차기 (front kick).")]
        public string label = "Pose";
        [Tooltip("Clip time of the pose, in seconds.")]
        public float time;
        public Mode mode = Mode.Hold;
        [Tooltip("How much of the clip before the pose the ghost plays to show the motion, in clip seconds.")]
        public float leadIn = 1.0f;
        [Tooltip("Peak mode: how much of the clip after the pose to play before the ghost resets, in clip seconds.")]
        public float followThrough = 0.35f;
        [Tooltip("Turns the pose relative to the wall, in degrees. 0 faces the wall; ±90 puts a side kick in profile.")]
        public float yawOffset;
        [Tooltip("Measured by the Editor tool: the body's facing at the pose in the clip's frame, in degrees.")]
        public float clipFacingYaw;
        [Tooltip("Front view of the pose for the wall (rendered by the Editor tool).")]
        public Texture2D card;
        [Tooltip("Optional reference photo from the motion-capture set.")]
        public Texture2D snapshot;
        [Tooltip("Measured by the Editor tool: the ten limb directions of the pose in the wall frame " +
                 "(x = visitor's right, y = up, z = toward the wall), for the matcher. See LimbMatcher.Segments.")]
        public Vector3[] limbDirections = new Vector3[0];
    }
}
