# CREPAN Dataset

Cognitive REframing with PANic-related Beliefs

### 1. Overview

CREPAN is a task-oriented dialogue benchmark designed from a Cognitive Behavioral Therapy (CBT) perspective.
The dataset models therapist–client dialogues in which the therapist identifies and addresses the client’s maladaptive beliefs and cognitive distortions related to panic and anxiety symptoms on a turn-by-turn basis.

CREPAN is constructed to evaluate Sequential Self-feeding Slot Prediction (S³), where each system turn contains only the belief slots that are identifiable from the current dialogue context, without explicitly carrying over all belief slots from previous turns.

### 2. Data Format

Each data instance corresponds to a single dialogue and is stored in JSON format as follows:

```json
{
  "dialogue_id": 142,
  "dialogue": [
    {
      "role": "system",
      "content": "…",
      "belief": {}
    },
    {
      "role": "client",
      "content": "…"
    }
  ]
}
```

#### **Roles**

- `system`: Therapist role following CBT principles
- `client`: Client experiencing panic- or anxiety-related difficulties

#### **Belief Slots**

The belief field appears only in system turns and represents the belief-related information inferred by the therapist from the current dialogue context.  
Belief slots may be empty in early turns when insufficient information is available and are annotated only when they can be identified from the current turn.

```json
{
  "event": "string",
  "symptoms": ["string", "..."],
  "thought": "string",
  "cognitive distortion": "string"
}
```

### 3. Dataset Splits

CREPAN is divided into train and test splits.

| Category                        | Total  | Train  | Test   |
| ------------------------------- | ------ | ------ | ------ |
| Number of dialogues             | 6,862  | 5,491  | 1,371  |
| Number of utterances            | 75,645 | 60,481 | 15,164 |
| Average utterances per dialogue | 11.024 | 11.015 | 11.061 |
| Average words per utterance     | 18.646 | 18.632 | 18.701 |

### 4. Cognitive Distortion Labels

CREPAN covers 10 cognitive distortion categories commonly defined in CBT.

#### **Cognitive Distortion Distribution (Train + Test)**:

| Cognitive Distortion           | Count |
| ------------------------------ | ----- |
| personalization or blame       | 994   |
| selective abstraction          | 990   |
| overgeneralizing               | 916   |
| labeling                       | 898   |
| emotional reasoning            | 888   |
| black-and-white thinking       | 885   |
| magnification and minimization | 878   |
| 'should' statements            | 867   |
| disqualifying the positive     | 834   |
| jumping to conclusions         | 753   |

#### **Client-side Cognitive Distortion Distribution (Train + Test)**

The following table shows distortions explicitly expressed in client utterances.

| Cognitive Distortion           | Count |
| ------------------------------ | ----- |
| personalization or blame       | 195   |
| magnification and minimization | 186   |
| 'should' statements            | 173   |
| black-and-white thinking       | 170   |
| selective abstraction          | 145   |
| labeling                       | 140   |
| overgeneralizing               | 125   |
| emotional reasoning            | 107   |
| jumping to conclusions         | 100   |
| disqualifying the positive     | 89    |

### 5. Symptom Labels

CREPAN includes a diverse set of panic- and anxiety-related symptoms.

| Symptom                                                                              | Count |
| ------------------------------------------------------------------------------------ | ----- |
| chest pains                                                                          | 593   |
| fear of losing control, going 'crazy', or doing something embarrassing               | 587   |
| racing or pounding heartbeat                                                         | 585   |
| sense of unreality                                                                   | 584   |
| flushes or chills                                                                    | 578   |
| light-headedness                                                                     | 577   |
| difficulty breathing                                                                 | 573   |
| sense of being overwhelmed by fright and terror, with accompanying physical distress | 573   |
| nausea                                                                               | 566   |
| fear of dying                                                                        | 552   |
| tingling or numbness in the hands                                                    | 549   |
| dizziness                                                                            | 546   |
