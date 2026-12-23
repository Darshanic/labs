Privacy Guard: A Hybrid Local-Inference Framework for Context-Aware Social Media Privacy Protection Using Explainable Subject Preservation and Deterministic Risk Scoring

+----------------------------------------+----------------------------------------+----------------------------------------+----------------------------------------+
| Nidhishree Ganesh                      | Darshan Induvalu Chandrasekhar         | Moulya Shree Venkatesh                 | Madhusudan Shekharappa                 |
|                                        |                                        |                                        |                                        |
| *Department of CSE (AI&ML)*            | *Dept. of CSE (AI&ML)*                 | *Dept. of CSE (AI&ML)*                 | *Dept. of CSE (AI&ML)*                 |
|                                        |                                        |                                        |                                        |
| *Vidyavardhaka College of Engineering* | *Vidyavardhaka College of Engineering* | *Vidyavardhaka College of Engineering* | *Vidyavardhaka College of Engineering* |
|                                        |                                        |                                        |                                        |
| *Mysuru, India*                        | *Mysuru, India*                        | *Mysuru, India*                        | *Mysuru, India*                        |
|                                        |                                        |                                        |                                        |
| nidhishree@vvce.ac.in                  | vvce23cseaiml0088@vvce.ac.in           | vvce23cseaiml0055@vvce.ac.in           | vvce23cseaiml0131@vvce.ac.in           |
+----------------------------------------+----------------------------------------+----------------------------------------+----------------------------------------+

***Abstract---*Posting photos and videos takes seconds, but each upload can reveal faces, licence plates, identity documents, and readable text to viewers the poster never had in mind. Recent generative and diffusion-based anonymizers give very realistic output, yet real-world adoption is limited by several things: protection that does not consider who the picture is actually about, obfuscation whose reversibility is rarely tested, detectors assumed to be present without checking, and no numeric feedback on exposure before sharing. This paper introduces PrivacyGuard, an entirely on-device framework for context-aware anonymization of images and video. It couples a general-purpose object detector with a dedicated face detector, picks the main subject through an explainable multi-factor geometric score, states openly which detector categories were truly available, applies deterministic blurring, pixelation, or blackout at region level, and calculates a rule-based 0--100 privacy-risk score both before and after protection. If the main subject cannot be determined with enough margin, the system abstains and protects every detected face. On a synthetic, hand-labelled suite of 48 cases, face, QR-code, barcode, and sensitive-text detection achieved precision and recall of 1.00, payment-card recall was 0.57, and no wrong main-subject choice was made in any ambiguous scenario. Protection reduced the risk score by 88.4% and 90.2% on two representative scenes. We further compare the framework with existing anonymizers, examine its resistance to reconstruction, and lay out a plan for validation on large real-world datasets.**

***Index Terms---*Context-aware anonymization, edge AI, explainable AI, main-subject preservation, offline processing, privacy risk scoring, social media privacy, YOLOv8, YuNet.**

I. INTRODUCTION

Every day, vast numbers of photos and short clips are shared on social platforms, and a single post often shows more than its author meant to share. Family pictures, street shots, and workplace photos regularly include bystanders, parked cars, printed papers, and legible signs. Asking the uploader to spot and remove every sensitive item manually is not realistic, so automatic protection that works on the device before the content is uploaded is a more practical option.

The common automated approach applies one uniform blur or pixelation to each detected face, no matter whether the face belongs to the subject of the photo or to someone walking past. A genuinely useful tool needs to go further: it should work out which faces matter to the purpose of the photograph, handle sensitive categories besides faces, and tell the user how much exposure the original held and how much is left after protection.

Work on learned anonymization has greatly improved visual quality. Conditional GANs swap a face for a synthetic identity \[1\], later methods extend the swap to the entire body \[2\], reversible designs merge generative and geometric priors \[3\], and diffusion models now retain expression, gaze, and pose while resisting re-identification \[4\]. Even so, surveys of deep segmentation methods still name real-time operation on constrained hardware as an unsolved problem \[5\], and studies of classical obfuscation show that blur and mosaicing can occasionally be reversed or beaten by learned recognizers \[6\], \[7\].

Four practical gaps result from this. (i) A detector locates every face but cannot say which one is the subject, so blanket blurring forces a trade-off between protecting privacy and keeping the photo\'s intent. (ii) Sensitive content covers very different categories---faces, plates, payment cards, identity documents, scannable codes, and free text---so a pipeline built for one category falls short. (iii) Uploading personal photos to a cloud anonymizer undermines the goal, since the content has already left the device. (iv) Quietly assuming a detector ran correctly, or protecting content without saying what is left, gives users a false sense of safety.

This paper presents PrivacyGuard, a local-inference framework built around these gaps. Its contributions are:

-   A dual-detector front end that combines a general object detector with a dedicated face detector and adds plate, card, document, text, and code detectors, all executing on the device;

-   An explainable main-subject rule based on a four-factor geometric score and a margin test, which abstains and protects every face whenever the subject is unclear;

-   Availability-aware reporting, so that a detector category that could not be run is flagged and never counted as safe;

-   A deterministic privacy-risk engine with per-category caps that scores the original image and, using only protection metadata, the protected output;

-   A single detection-and-scoring core shared by still-image, live-camera, and video workflows; and

-   An extended evaluation that, following peer review, compares the framework with existing anonymizers, studies reconstruction resistance, looks at the impact of the missing detectors, and defines a validation roadmap for large real-world data.

Beyond the core design, this revision deals with practical questions of scale, comparison, and robustness. Large real-world validation is planned on WIDER FACE and privacy-attribute data (Section VIII), and existing anonymizers are compared by scope because their optimisation target differs (Section VI-A). We also analyse how the still-missing plate and identity-document detectors would influence risk scores (Section VI-B), how latency might be lowered toward real-time use (Section VI-D), and why blackout withstands reconstruction better than blur or pixelation (Section VI-C).

We stress that the novelty is found in the decision, reporting, and scoring layer placed around existing detectors, not in a new detection or generation model. The remainder of the paper is organised as follows: Section II reviews related work, Section III describes the framework, Section IV the evaluation setup, Section V the results, Section VI the discussion, Section VII the limitations, Section VIII the roadmap, and Section IX concludes.

II\. RELATED WORK

*A. Generative and Reversible Anonymization*

CIAGAN conditions its generator on a chosen identity so that a detected face is swapped for a synthetic one while pose and expression are kept \[1\]. DeepPrivacy2 broadens this to full-body replacement, giving more convincing results in crowded scenes \[2\]. G2Face enables reversible anonymization by merging generative and geometric priors \[3\], while the diffusion method of Kung et al. conditions the denoising process on 3-D facial landmarks to preserve expression, gaze, and head pose \[4\]. These systems focus on how realistic the replacement looks. All of them treat each detected face the same way, none decides whose face should stay, none reports the exposure that remains, and the latter two presume GPU-class inference, which is hard to justify for everyday photo sharing.

*B. Detection and Scene-Understanding Components*

The YOLOv8 family provides single-stage detection, segmentation, and pose estimation at several size and speed levels \[8\]; YOLO5Face carries the same lineage over to faces \[9\]; and YuNet is a very compact face detector built for millisecond-level inference \[10\]. Vision transformers attain 88.55% top-1 ImageNet accuracy with large-scale pretraining \[11\], and their global representations might help decide which face is central, but their cost makes on-device use hard without distillation. A survey covering more than fifty segmentation methods observes that instance masks separate individual people well, whereas real-time deployment on limited hardware is still unresolved \[5\]. In every case, detection tells us "where" but not "which one to keep".

*C. Privacy Communication and Formal Guarantees*

A study of 655 participants found that privacy policies are difficult to understand and communicate few concrete consequences \[12\]; this supports the use of short, actionable signals, and PrivacyGuard\'s numeric risk score follows that direction. Differentially private training gives a formal limit on leakage from training data \[13\], but it targets a different problem from protecting regions within a single image, so it is not used here.

*D. Weaknesses of Classical Obfuscation*

Learned recognizers have been shown to identify faces, objects, and digits hidden behind mosaicing, blurring, and similar obfuscations \[6\], and redacted document text has been recovered from blurred or pixelated renderings in some conditions \[7\]. These findings influence our design: blackout, which removes the pixels completely, is regarded as the strongest option, and Section VI-C analyses what each operator can and cannot guarantee.

*E. Gap Summary*

Table I contrasts the scope of representative works with PrivacyGuard. To the best of our knowledge, none of the cited anonymizers brings together subject-aware selection, multi-category coverage, availability-aware reporting, and quantified exposure in a single CPU-deployable pipeline.

TABLE I

CAPABILITY COMPARISON WITH REPRESENTATIVE WORK

  -------------------- ---------------------------- --------------------------------------------------- ------------------- ---------------- ----------------
  **Method**           **Technique**                **Scope**                                           **Subject-aware**   **Risk score**   **Edge / CPU**

  CIAGAN \[1\]         cGAN replacement             Faces                                               No                  No               Not stated

  DeepPrivacy2 \[2\]   Generative, full body        Faces, bodies                                       No                  No               GPU-scale

  G²Face \[3\]         Reversible generative        Faces                                               No                  No               Not stated

  Kung et al. \[4\]    Diffusion replacement        Faces                                               No                  No               GPU-oriented

  YOLO5Face \[9\]      Detector only                Faces                                               No                  No               Yes

  PrivacyGuard         Blur / pixelate / blackout   Faces, cards, text, codes; plates and IDs pending   Yes                 Yes              Yes (CPU)
  -------------------- ---------------------------- --------------------------------------------------- ------------------- ---------------- ----------------

Entries reflect each work\'s published scope; "No" means the capability is not part of the method as published.

III\. PROPOSED FRAMEWORK

*A. Architecture Overview*

PrivacyGuard handles anonymization as a staged pipeline instead of one detect-and-blur call. The flow is I → D → C → G → A → G′ → O, where I is the input image, live frame, or video; D is multi-detector inference; C is context and main-subject classification; G is the original risk score; A is region-level anonymization; G′ is the residual risk recomputed from what was actually protected; and O is the delivered output (Fig. 1). No detection is anonymized purely on the strength of its own confidence: every candidate first goes through context and risk analysis, and the subject stage may refuse to commit, in which case all faces are treated as exposed.

+-----------------------------------------------------------------------+
| **Input: image / live frame / video**                                 |
|                                                                       |
| *upload, capture or select*                                           |
+-----------------------------------------------------------------------+
| **Detector loading and availability check**                           |
|                                                                       |
| *YOLOv8n, YuNet, plate/card/ID, EasyOCR, QR*                          |
+-----------------------------------------------------------------------+
| **Parallel multi-category detection**                                 |
|                                                                       |
| *persons, faces, documents, codes, text*                              |
+-----------------------------------------------------------------------+
| **Context-aware main-subject classification**                         |
|                                                                       |
| *preserve one face, or abstain: uncertain*                            |
+-----------------------------------------------------------------------+
| **Original privacy-risk score S**                                     |
|                                                                       |
| *category-capped, 0-100*                                              |
+-----------------------------------------------------------------------+
| **Region-level anonymization**                                        |
|                                                                       |
| *blur / pixelate / blackout*                                          |
+-----------------------------------------------------------------------+
| **Residual privacy-risk score S\'**                                   |
|                                                                       |
| *recomputed from protection metadata*                                 |
+-----------------------------------------------------------------------+
| **Protected output**                                                  |
|                                                                       |
| *image / live canvas / MP4*                                           |
+-----------------------------------------------------------------------+

Fig. 1. PrivacyGuard local anonymization pipeline. The highlighted stage can abstain, which sends every detected face to protection.

*B. Detector Loading and Availability Reporting*

All local models are loaded once at start-up behind a thread-safe wrapper, with confidence thresholds and inference sizes configured for each model. When a weight file is absent, the matching category is marked unavailable rather than being silently skipped, and this status is passed on to the risk assessment: a category the system was unable to check is never reported as safe. If any relevant category is unavailable, the assessment is labelled partial.

*C. Multi-Object, Face, and Privacy-Object Detection*

General scene objects such as people and vehicles come from an unmodified YOLOv8n model \[8\], while faces are localised by a separate OpenCV YuNet detector \[10\]. The two run in parallel on cached, detector-sized views of the frame using a bounded worker pool, and a Fast, Balanced, or Accuracy profile trades resolution against latency. Dedicated YOLO-based detectors for plates, payment cards, and identity documents check every label against the model\'s own class contract, so a class outside the contract can never count as a positive. The card detector includes a geometry guard that drops elongated, non-card-shaped candidates, and document detections are cross-checked against faces so that a portrait printed on an ID is left out of person-level risk.

*D. Text, QR-Code, and Barcode Analysis*

Local EasyOCR \[14\] extracts text, and a deterministic regular-expression classifier then tags it as a phone number, e-mail address, PAN-like or Aadhaar-like identifier, card number, postal address, PIN code, URL, or expiry date. In the Fast and Balanced profiles, OCR is run only on bounded document, card, plate, or text-like crops; the Accuracy profile reads the entire frame to improve recall. OpenCV routines detect and decode QR codes and EAN-8, EAN-13, UPC-A, and UPC-E barcodes, recover their polygons, and sort the decoded payloads into URL, payment, contact, or Wi-Fi classes without ever opening a link, starting a payment, or running any content.

*E. Explainable Main-Subject Classification*

Each detected face i receives a weighted score built from four observable factors: its relative area aᵢ, its normalised distance dᵢ from the image centre, the detector confidence cᵢ, and an indicator pᵢ showing whether the face sits inside a detected person box:

sᵢ = w₁aᵢ + w₂(1 − dᵢ) + w₃cᵢ + w₄pᵢ (1)

with non-negative configured weights wₖ. Let s(1) ≥ s(2) denote the two highest scores (with s(2) = 0 when only one face exists). The top-scoring face is kept visible only if

s(1) ≥ τ and s(1) − s(2) ≥ δ (2)

where τ is a minimum score and δ is a required margin. If either condition fails, the subject is reported as uncertain and every face is protected, so an ambiguous scene never leads to an unsupported guess about whose face remains visible. Since each term can be observed directly, the decision can be explained to the user factor by factor.

*F. Deterministic Privacy-Risk Scoring*

Each retained detection j in category k adds a contribution of

rⱼ = bₖ · qⱼ · vⱼ (3)

where bₖ is the base weight of the category, qⱼ is a confidence multiplier, and vⱼ is a visibility multiplier linked to how large or central the region is. Category totals are capped so that no single category can dominate:

S = N( Σₖ min( Cₖ, Σⱼ∈ₖ rⱼ ) ) (4)

where Cₖ are the caps and N(·) is a normalisation onto 0--100 that uses largest-remainder allocation, so the displayed category breakdown always adds up exactly to the headline score. The same calculation is repeated on protection metadata to get the residual score S′ without running any detector again.

*G. Region-Level Anonymization*

Validated regions are protected using Gaussian blur, pixelation, or blackout at Low, Medium, or High strength, each with a category-specific padding ratio so that the edges of the region are fully covered. Anonymization is carried out only after scoring, so the protection stage can never alter a region that the risk engine has not already counted, and the operation does not depend on detection confidence.

*H. Embedded Multi-Modal Execution*

The shared core is available in three modes. The still-image workflow reuses a time-limited analysis session so that protection does not repeat detection. The live-camera workflow analyses downscaled frames at different rates for each detector group, tracks regions with a miss-grace period and stale-frame rejection, and falls back to a full-frame safety blur if detection becomes unavailable. The video workflow samples frames at a profile-dependent interval, links detections into short tracks, and re-encodes a protected MP4, optionally with H.264 and the original audio.

IV\. EXPERIMENTAL SETUP

*A. Validation Suite*

A synthetic, hand-labelled suite exercised every detector as well as the context and scoring logic, without using any real personal image, identity number, or payment detail (Table II). Ground-truth face boxes were annotated independently. Detections were paired with ground truth through one-to-one greedy Intersection-over-Union (IoU) matching, using a threshold of 0.45 for faces and 0.25 for mixed-scene privacy objects, whose boxes may leave out quiet zones.

TABLE II

VALIDATION FIXTURE DISTRIBUTION (SYNTHETIC, HAND-LABELLED; NO REAL PERSONAL DATA)

  --------------------------------------------------------- -------------
  **Validation category**                                   **Cases**

  Face detection (positive + negative controls)             9

  Main-subject scenarios (1/2/3-person, ambiguous)          7

  Payment-card cases (positive + negative)                  14

  Sensitive-text categories (positive + negative)           10

  QR payload classes                                        6

  Barcode (EAN-13) cases                                    1

  Difficult multi-object scene (plate/card/doc/QR/text)     1

  Total                                                     48
  --------------------------------------------------------- -------------

*B. Metrics*

Detection is evaluated with precision (Prec), recall (Rec), and F1:

Prec = TP / (TP + FP) (5)

Rec = TP / (TP + FN) (6)

F1 = 2·Prec·Rec / (Prec + Rec) (7)

Main-subject classification is categorical. Let role_pred(c) be the role assigned in test case c (main subject, background face, or the safe uncertain state) and role_gold(c) the hand-labelled role; then

correct(c) = 1 if role_pred(c) = role_gold(c), else 0 (8)

so the safe fallback is scored as a proper outcome in its own right and not as a miss. Privacy Risk Reduction (PRR) compares the score S_before computed on raw detections with S_after computed from protection metadata, and Detector Coverage (DC) is the share of configured categories that were genuinely available:

PRR = (S_before − S_after) / S_before × 100 (9)

DC = N_avail / N_total × 100 (10)

Mean stage latency is the arithmetic mean of the per-case latencies,

L_avg = (1/n) Σᵢ₌₁ⁿ lᵢ (11)

taken over the n cases that exercise the stage. All experiments ran in a CPU-only, headless environment. The plate and identity-document detectors were left out of scoring because their dedicated weights are not installed; they are reported as unavailable and not estimated.

V. RESULTS

*A. Detection Performance*

Table III shows that categories with installed detectors perform at or close to ceiling: faces, QR codes, and barcodes reach perfect precision and recall, and sensitive-text classification is perfect on the tested set once a narrow phone-number digit-confusion fix was applied. Payment cards are the weakest available category, with perfect precision but a recall of 0.57, since rotated, hand-occluded, and cluttered cards are frequently missed.

TABLE III

DETECTION RESULTS ON THE VALIDATION SUITE

  ---------------------------------- ------------ ------------ ------------
  **Detector**                       **Prec.**    **Rec.**     **F1**

  Faces (YuNet)                      1.00         1.00         1.00

  Payment cards (YOLO)               1.00         0.57         0.73

  Sensitive text (OCR)               1.00         1.00         1.00

  QR codes                           1.00         1.00         1.00

  Barcodes (EAN-13)                  1.00         1.00         1.00

  Mean over available detectors      1.00         0.91         0.95
  ---------------------------------- ------------ ------------ ------------

Plate and ID detectors are unavailable and excluded.

*B. Main-Subject Classification*

Table IV shows the intended behaviour: in every ambiguous or occlusion-affected scenario the system never made a confident but incorrect selection. The margin test moved it to the uncertain state, which protects all faces. The same was observed in a live end-to-end demonstration, where two closely scored candidates led the system to anonymize both faces instead of risking the exposure of the wrong person.

TABLE IV

MAIN-SUBJECT CLASSIFICATION OUTCOMES

  ------------------------------------------- ----------------------------------------------
  **Scenario**                                **Outcome**

  Single or clearly prominent subject         Correctly identified in all cases

  Multiple similarly scored candidates        Deferred to uncertain; zero wrong selections

  Brief live-frame occlusion of the subject   Fails safe to uncertain within ≈150 ms
  ------------------------------------------- ----------------------------------------------

*C. Performance Profiles*

Table V presents the trade-off between resolution and latency on a difficult 1920×1280 multi-object scene. The Accuracy profile recovers one additional region (document PIN text, via bounded full-frame OCR) at about seven times the latency of Fast or Balanced, which behave nearly identically once an earlier QR-retry gap was fixed. The remaining plate and document misses are caused by the unavailable weights and not by detection failure, which is why they are reported separately.

TABLE V

PERFORMANCE-PROFILE COMPARISON ON A DIFFICULT 1920×1280 SCENE

  ------------- ------------- ------------- -----------------------------------
  **Profile**   **Latency**   **Regions**   **Misses**

  Fast          14.2 s        6             3 (plate, document, document PIN)

  Balanced      12.9 s        6             3 (plate, document, document PIN)

  Accuracy      88.6 s        7             2 (plate, document)
  ------------- ------------- ------------- -----------------------------------

*D. Error and Coverage Analysis*

Table VI separates two reliability concerns. A general aspect-ratio guard eliminated the only card false positive observed (a remote control detected at 0.60 confidence) without discarding any true card, giving 0/7 false positives on negatives. Recall on truly difficult card presentations remains at zero for those three cases, matching the 0.57 category recall. Only five of the seven configured categories are available, so the assessment is marked partial whenever a missing category is relevant, and a user is never told an image was fully checked when it was not.

TABLE VI

DETECTOR ERROR AND COVERAGE ANALYSIS

  ------------------------------------------------- -----------------------------
  **Stage**                                         **Rate**

  Card false positives before geometry guard        14.3% (1/7 negatives)

  Card false positives after geometry guard         0.0% (0/7 negatives)

  Card recall on rotated/occluded/cluttered cases   0.0% (0/3 positives)

  Detector categories genuinely available           71.4% (5/7)
  ------------------------------------------------- -----------------------------

*E. Latency*

Table VII confirms that OCR and card inference account for most of the end-to-end time, which is why the live and video workflows schedule them at coarser intervals than face detection instead of running every module on every frame.

TABLE VII

LOCAL INFERENCE LATENCY BY STAGE (CPU)

  ----------------------------------------- -----------------------------
  **Processing stage**                      **Mean latency**

  Face detection (YuNet)                    723.5 ms

  QR detection and decode                   204.7 ms

  Barcode detection and decode              226.9 ms

  Payment-card detection                    7.40 s

  Sensitive-text OCR (positive image)       43.33 s

  Live-frame face-only analysis             ≈150 ms (≈6.5 analyses/s)

  Video protection (2 people, 36 frames)    20.0 s (1.8 processing FPS)
  ----------------------------------------- -----------------------------

*F. Risk Reduction*

On a real photograph, the engine scored the original at 43/100 ("Elevated") and the result after pixelating five regions at medium strength as "Low", a reduction of 88.4% according to (9). A second, more cluttered synthetic scene dropped from 92/100 to 9/100, a 90.2% reduction, after six de-duplicated regions were blacked out. These are case-level demonstrations and not a benchmark of general protection accuracy, and, as Section VI-B explains, they depend on which detectors were available.

VI\. DISCUSSION

*A. Positioning Against Existing Frameworks*

A numerical head-to-head comparison with the generative anonymizers in Table I is not currently meaningful, because they optimise a different objective: the image realism of a replaced face or body, usually judged by visual-quality and identity-distance measures, with GPU inference. PrivacyGuard instead optimises the correctness of the protect-or-preserve decision, multi-category coverage, honest reporting, and CPU deployability. None of the cited works exposes a subject-selection decision, an exposure score, or detector-availability status that could be compared. The contribution is therefore a different layer of the problem, one that could in principle sit in front of a generative replacement stage. A like-for-like quality comparison would need a replacement model plugged into our protection stage, which we list as future work.

*B. Anticipated Effect of Plate and ID Detectors*

The risk figures reported here depend on the five available categories. In a scene containing an undetected plate or identity document, S_before understates the real exposure, so the PRR from (9) is measured against an incomplete baseline. This is precisely the situation that the partial status flags. Once those detectors are installed, three properties of the scoring design limit the expected change: contributions are non-negative, each category is capped by Cₖ in (4), and protection is applied only after scoring. Newly detected regions can therefore raise S_before by no more than their category caps, and if they are then protected they return to a near-zero residual, so the post-protection score should remain low while the headline reduction becomes a more faithful measure of true exposure. We do not claim a numeric prediction: it will be reported, together with the partial flag, after the weights are obtained and the scenes are re-scored (Section VIII).

*C. Reconstruction and Re-Identification Resistance*

We have not yet attacked PrivacyGuard\'s outputs empirically, so we limit our claims to what follows from how the operators are built. Blackout sets every pixel of the padded region to a constant; no information about the original content stays inside it, so the region cannot be inverted from the output. Residual identity cues can still remain outside the box (hair, clothing, body shape, background context, and file metadata), and how exposed they are depends on detector coverage and padding. Gaussian blur and pixelation lose detail but are not information-free, and earlier work shows that learned recognizers \[6\] and text-recovery methods \[7\] can exploit what is left, with success that depends on strength.

For this reason we recommend blackout, or High strength, for identity-bearing faces and for text and document regions, and regard Low and Medium blur as appearance-preserving options for non-sensitive content. The planned attack protocol protects faces from a public benchmark with each operator and strength, then measures (a) direct recognition on the protected crops with a pretrained recognizer \[15\], and (b) recognition after learned deblurring, inpainting, or diffusion restoration. We will report rank-1 identification and the verification true-accept rate at a fixed false-accept rate, relative to the unprotected baseline.

*D. Reducing Latency Toward Real-Time Use*

Table VII shows that real-time operation is realistic today only for the lightweight face path (≈150 ms per analysis); we make no real-time claim for CPU OCR or card detection. Five measures address the dominant costs: (i) gating OCR with a lightweight text-region detector so that recognition runs only where text is likely; (ii) INT8 quantization and ONNX Runtime export of the YOLO-based models; (iii) wider use of tracking so that detectors run on keyframes and regions are carried between them; (iv) a low-resolution first-pass detection with high-resolution re-checks of candidate regions only; and (v) optional use of a GPU or mobile NPU where available. Each will be evaluated against the stage latencies in Table VII.

VII\. LIMITATIONS AND THREATS TO VALIDITY

The suite is small and synthetic (48 cases), so the study shows that the mechanisms behave correctly and does not establish general accuracy. Perfect scores over few trials carry wide uncertainty: under the rule of three, zero errors in n independent trials limit the true error rate only to about 3/n at 95% confidence, which is roughly 33% for the nine face cases and 43% for the seven subject scenarios if they are treated as independent trials. The synthetic-to-real gap, the lenient IoU of 0.25 for privacy objects, and annotation by a single team may also flatter the results. Plate and identity-document detectors are unavailable; an unavailable category does not mean its risk is absent, only that it was not evaluated. Card recall needs representative training data, since lowering the confidence threshold produced no additional true positives. Main-subject reliability is bounded by the face and person detectors, because a missed face cannot be scored. Blur, pixelation, and blackout have not been tested against reconstruction attacks. Finally, live frame-rate stability, flicker, and audio-preserving export without an external FFmpeg build could not be certified in a headless setting and require on-device validation.

VIII\. VALIDATION ROADMAP AND FUTURE WORK

Table VIII lists the studies that will replace the current synthetic evidence with real-world evidence. In addition, we will obtain or train plate and identity-document weights, evaluate a distilled diffusion-based replacement stage against reconstruction attacks, extend text detection to curved and stylised scene text on clothing, posters, and banners, and gather a balanced set of Indian social-media images across scenes and lighting conditions for a user study on whether the risk score changes sharing decisions \[12\].

TABLE VIII

PLANNED VALIDATION STUDIES

  ------------------------- -----------------------------------------------------------------------------------------------------------
  **Goal**                  **Data and protocol**

  Face detection at scale   WIDER FACE \[16\]; precision, recall, and F1 at IoU 0.45

  Subject-role accuracy     Hand-labelled real photographs with one, two, and many faces, scored with (8); report the abstention rate

  Multi-category exposure   Privacy-attribute images such as VISPR \[17\] plus a collected social-media set; per-category recall

  Plates and IDs            Install or train weights; re-score the Table V scene and report conditional versus complete PRR

  Reconstruction            Recognition and restoration attacks per Section VI-C

  Latency                   INT8/ONNX models; stage latencies versus Table VII
  ------------------------- -----------------------------------------------------------------------------------------------------------

IX\. CONCLUSION

PrivacyGuard is a local-inference framework that regards every detection as a candidate for a downstream context and risk decision, not as an automatic target for anonymization. It brings together dedicated detectors, an explainable main-subject rule that abstains when unsure, availability-aware reporting, deterministic region-level protection, and a rule-based risk score with residual comparison across image, live, and video modes. On a small synthetic suite it achieved perfect face, QR-code, barcode, and sensitive-text results, never chose a wrong main subject in ambiguous scenes, and lowered risk scores by 88.4% and 90.2% on two scenes. The extended analysis states the remaining limits plainly: unavailable plate and ID detectors, weak card recall, slow CPU OCR, and untested reconstruction resistance. These support the central argument that separating probabilistic detection from a deterministic, explainable protection-and-scoring layer is a workable route to trustworthy, locally deployable privacy tools, and the roadmap in Section VIII sets out how that claim will be tested on real data. In particular, card recall needs representative training data, plate and identity-document weights will be added and the images re-scored, latency work will concentrate on OCR gating, INT8/ONNX export, and keyframe tracking, and reconstruction resistance will be measured empirically, with blackout recommended for faces and text until then.

REFERENCES

\[1\] M. Maximov, I. Elezi, and L. Leal-Taixé, "CIAGAN: Conditional identity anonymization generative adversarial networks," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020, pp. 5447--5456.

\[2\] H. Hukkelås and F. Lindseth, "DeepPrivacy2: Towards realistic full-body anonymization," in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2023, pp. 1329--1338.

\[3\] H. Yang et al., "G2Face: High-fidelity reversible face anonymization via generative and geometric priors," IEEE Trans. Inf. Forensics Security, vol. 19, pp. 8773--8785, 2024.

\[4\] H.-W. Kung, T. Varanka, S. Saha, T. Sim, and N. Sebe, "Face anonymization made simple," in Proc. IEEE/CVF WACV, 2025, pp. 1040--1050.

\[5\] S. Minaee et al., "Image segmentation using deep learning: A survey," IEEE Trans. Pattern Anal. Mach. Intell., vol. 44, no. 7, pp. 3523--3542, Jul. 2022.

\[6\] R. McPherson, R. Shokri, and V. Shmatikov, "Defeating image obfuscation with deep learning," arXiv:1609.00408, 2016.

\[7\] S. Hill, Z. Zhou, L. Saul, and H. Shacham, "On the (in)effectiveness of mosaicing and blurring as tools for document redaction," Proc. Privacy Enhancing Technol., vol. 2016, no. 4, pp. 403--417, 2016.

\[8\] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," Ultralytics, 2023. \[Online\]. Available: https://github.com/ultralytics/ultralytics

\[9\] D. Qi, W. Tan, Q. Yao, and J. Liu, "YOLO5Face: Why reinventing a face detector," arXiv:2105.12931, 2021.

\[10\] W. Wu, H. Peng, and S. Yu, "YuNet: A tiny millisecond-level face detector," Mach. Intell. Res., vol. 20, no. 5, pp. 656--665, 2023.

\[11\] A. Dosovitskiy et al., "An image is worth 16×16 words: Transformers for image recognition at scale," in Proc. Int. Conf. Learn. Represent. (ICLR), 2021.

\[12\] D. Ibdah, N. Lachtar, S. M. Raparthi, and A. Bacha, "Why should I read the privacy policy, I just need the service?: A study on attitudes and perceptions toward privacy policies," IEEE Access, vol. 9, pp. 166465--166487, 2021.

\[13\] M. Abadi et al., "Deep learning with differential privacy," in Proc. ACM SIGSAC Conf. Comput. Commun. Secur. (CCS), 2016, pp. 308--318.

\[14\] JaidedAI, "EasyOCR: Ready-to-use OCR," GitHub repository, 2020. \[Online\]. Available: https://github.com/JaidedAI/EasyOCR

\[15\] J. Deng, J. Guo, N. Xue, and S. Zafeiriou, "ArcFace: Additive angular margin loss for deep face recognition," in Proc. IEEE/CVF CVPR, 2019, pp. 4690--4699.

\[16\] S. Yang, P. Luo, C. C. Loy, and X. Tang, "WIDER FACE: A face detection benchmark," in Proc. IEEE/CVF CVPR, 2016, pp. 5525--5533.

\[17\] T. Orekondy, B. Schiele, and M. Fritz, "Towards a visual privacy advisor: Understanding and predicting privacy risks in images," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 3686--3695.
