using System;
using UnityEngine;

// Drives the instructor ghost (Assets/Poomsae InstructorGhost) from the photo booth instead of its test stepper
// (PoomsaeGuide, turned off here): the ghost shows the key pose of this headset participant's current booth target,
// from the booth guide's status (PhotoBoothGuide.LatestStatus, this slot's own target), and hides when the booth
// is not matching (session done, cooldown after a shot, no booth) or the avatar picker is open.
//  - targets[i] is the booth target name of the sequence's pose i (photobooth config_taekwon4.json "targets",
//    same order as Taegeuk5_FourCut: hammer fist, ready stance, front kick, side kick).
//  - The ghost follows the body the participant picked (QuestAvatarChoice turns one QuestBodyIK on): the active
//    QuestBodyIK's Animator becomes the ghost's player, with its webcam legs and tracking space.
[DefaultExecutionOrder(90)] // before InstructorGhost (100)
public sealed class BoothGhostLink : MonoBehaviour
{
    public InstructorGhost ghost;
    [Tooltip("Optional: the pose card on the VR wall, shown with the pose.")]
    public PoseCardDisplay card;
    [Tooltip("This headset's booth guide (QuestBoothPanels.guide).")]
    public PhotoBoothGuide guide;
    [Tooltip("Booth target name of each pose of the ghost's sequence, in order.")]
    public string[] targets = { "hammer_fist", "ready_stance", "front_kick", "side_kick" };
    [Tooltip("Booth states in which the ghost shows (BoothStatusMessage.state).")]
    public string[] playStates = { "matching", "no-template" };

    [Header("Read only")]
    public string status = "";

    private QuestBodyIK body;
    private float nextBodySearch;

    private void Awake()
    {
        if (ghost == null) ghost = GetComponent<InstructorGhost>();
        foreach (var stepper in FindObjectsByType<PoomsaeGuide>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            stepper.enabled = false; // the booth decides the pose now
    }

    private void Update()
    {
        if (ghost == null) { status = "No InstructorGhost."; return; }
        FollowBody();

        BoothStatusMessage s = guide != null ? guide.LatestStatus : null;
        int index = s != null && Array.IndexOf(playStates, s.state) >= 0 && !string.IsNullOrEmpty(s.target)
            ? Array.IndexOf(targets, s.target) : -1;
        if (QuestAvatarChoice.IsPicking || body == null) index = -1;

        if (index < 0)
        {
            if (ghost.Current >= 0) ghost.Hide();
            status = s == null ? "Waiting for the booth." : body == null ? "No active body (QuestBodyIK)."
                : QuestAvatarChoice.IsPicking ? "Avatar picker open." : $"Hidden (state {s.state}, target '{s.target}').";
            return;
        }
        if (index != ghost.Current)
        {
            ghost.ShowPose(index);
            if (card != null && ghost.sequence != null && index < ghost.sequence.poses.Count)
                card.Show(ghost.sequence.poses[index], index, ghost.sequence.poses.Count);
        }
        status = $"Showing '{s.target}' (pose {index + 1}).";
    }

    // The participant's body: the active QuestBodyIK (the avatar they picked).
    private void FollowBody()
    {
        if (body != null && body.isActiveAndEnabled) return;
        body = null;
        if (Time.unscaledTime < nextBodySearch) return;
        nextBodySearch = Time.unscaledTime + 0.5f;
        foreach (var b in FindObjectsByType<QuestBodyIK>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
        {
            if (!b.isActiveAndEnabled) continue;
            body = b;
            ghost.player = b.GetComponent<Animator>();
            ghost.webcamLegs = b.webcamLegs;
            if (b.trackingSpace != null) ghost.trackingSpace = b.trackingSpace;
            break;
        }
    }
}
