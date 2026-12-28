# Patient Appointment No-Show Prediction Model

**Project:** Healthcare Management Platform\
**Model priority:** 2 --- High product value\
**Model category:** Supervised machine learning · Binary classification\
**Primary purpose:** Estimate the likelihood that a booked patient will
miss an appointment so the hospital can take helpful, proportionate
follow-up actions.

------------------------------------------------------------------------

## 1. Executive summary

The Patient Appointment No-Show Prediction Model estimates the
probability that a patient will not attend a scheduled appointment.

The model is a **decision-support tool**, not an appointment gatekeeper.
Every valid appointment remains booked and available to the patient
unless the patient or an authorized staff member changes it through the
normal appointment-management process.

A prediction is uncertain. A high-risk patient may attend, and a
low-risk patient may miss the appointment. The model must never
automatically cancel, block, deprioritize, or deny an appointment.

## 2. Problem and business value

Missed appointments can leave clinician time unused, disrupt clinic
schedules, delay care for other patients, and create avoidable
administrative work.

The model can help a hospital:

-   Identify appointments that may benefit from an additional reminder
    or confirmation call.
-   Prioritize staff outreach when time and communication resources are
    limited.
-   Offer patients a convenient way to confirm, cancel, or voluntarily
    reschedule.
-   Understand attendance patterns by clinic, appointment type, day, or
    lead time.
-   Improve operational planning using observed attendance trends.

The model does **not** guarantee that a slot will be filled or that a
patient will attend.

## 3. Model abstract

  -----------------------------------------------------------------------
  Item                                Description
  ----------------------------------- -----------------------------------
  Model name                          Patient Appointment No-Show
                                      Prediction

  ML task                             Binary classification

  Prediction target                   Whether a booked appointment is
                                      recorded as a no-show

  Inputs                              Appointment details and permitted
                                      historical attendance information

  Output                              Estimated no-show probability, risk
                                      band, and prediction timestamp

  Main users                          Appointment staff, clinic managers,
                                      operations teams

  Main system integration             Appointment management, patient
                                      communication, analytics dashboard
  -----------------------------------------------------------------------

### Example output

-   No-show probability: `0.72`
-   Risk band: `High`
-   Prediction generated: `At booking` or another explicitly defined
    prediction time
-   Suggested operational action:
    `Offer a confirmation call or reminder`

The probability and risk band are illustrative. Risk thresholds must be
selected using validation data, operational capacity, and the relative
costs of missed appointments and unnecessary outreach.

## 4. How the model is used in the product

### 4.1 Appointment management

-   The appointment is created and stored through the normal booking
    workflow.
-   The model adds a risk estimate to the appointment record.
-   The estimate is informational; it does not change the appointment's
    status.
-   Patients retain the normal ability to attend, cancel, or request
    rescheduling.

### 4.2 Patient communication

Possible actions, subject to patient communication preferences and
applicable consent/privacy requirements:

  -----------------------------------------------------------------------
  Risk band                           Example action
  ----------------------------------- -----------------------------------
  Low                                 Standard appointment reminder

  Medium                              Standard reminder and, where
                                      appropriate, a follow-up
                                      confirmation request

  High                                Prioritized personal confirmation
                                      call or an additional reminder
  -----------------------------------------------------------------------

Communication should be respectful and non-stigmatizing. Do not send
excessive messages. Provide a clear way for patients to confirm or
request a change.

### 4.3 Doctor and clinic scheduling

-   Show aggregate attendance-risk trends to authorized operations
    staff.
-   Help teams plan reminder workloads.
-   Support voluntary rescheduling when a patient says they cannot
    attend.
-   Use historical trends to inform staffing and clinic planning.

Do not automatically overbook based only on a risk score. Any
overbooking policy would require separate operational, clinical, legal,
and patient-safety review.

### 4.4 Hospital analytics

Potential dashboard measures:

-   Appointments booked, attended, cancelled, and recorded as no-show.
-   No-show rate over time.
-   Attendance patterns by department, clinic, appointment lead time,
    and time of day.
-   Outreach attempts and patient responses.
-   Model performance and calibration over time.

## 5. End-to-end workflow

1.  **Patient books an appointment.** The appointment is saved normally.
2.  **Model receives eligible information.** Only information available
    at the defined prediction time is used.
3.  **Model estimates no-show probability.** The system records the
    score, model version, and prediction time.
4.  **System assigns a risk band.** Thresholds are configured and
    monitored.
5.  **Staff or communication workflows respond.** They may send
    reminders or offer confirmation; they do not remove the appointment.
6.  **Appointment remains active.** It stays booked unless the patient
    or authorized staff changes it through the standard workflow.
7.  **Actual outcome is recorded.** Attendance, cancellation,
    rescheduling, or no-show is captured using clear definitions.
8.  **Performance is monitored.** Outcomes are compared with predictions
    to assess reliability and identify drift.

### Workflow diagram

``` text
Patient books appointment
          |
          v
Appointment saved as booked
          |
          v
Eligible appointment data sent to model
          |
          v
No-show probability estimated
          |
          v
Risk band displayed to authorized staff
          |
          +------------------------------+
          |              |               |
          v              v               v
        Low            Medium           High
          |              |               |
          v              v               v
    Standard         Reminder /       Prioritized
    reminder         confirmation     confirmation
                     request           outreach
          |              |               |
          +--------------+---------------+
                         |
                         v
             Appointment remains booked
                         |
                         v
          Patient attends / cancels /
             reschedules / no-shows
                         |
                         v
               Actual outcome recorded
                         |
                         v
                Monitoring and review
```

## 6. Candidate input features and data types

The exact features depend on the dataset and on what the hospital
legitimately collects.

  -----------------------------------------------------------------------
  Feature                 Typical data type       Example
  ----------------------- ----------------------- -----------------------
  Patient ID              String / identifier     `P1024`

  Appointment ID          String / identifier     `A5021`

  Age                     Integer                 `35`

  Gender                  Categorical, if         Dataset-specific
                          justified               

  Appointment date        Date/time               `2026-12-20`

  Booking date            Date/time               `2026-12-10`

  Booking lead time       Integer                 `10` days

  Department / clinic     Categorical             `Cardiology`

  Doctor or provider ID   Categorical identifier  `DOC101`

  Previous appointment    Integer                 `8`
  count                                           

  Previous no-show count  Integer                 `2`

  Previous attendance     Float                   `0.85`
  rate                                            

  Appointment weekday     Categorical             `Monday`

  Appointment time        Time / categorical      `10:30`

  Reminder sent before    Boolean                 `True`
  prediction time                                 

  Reminder channel        Categorical             `SMS`

  Distance or travel      Numeric, only if        Dataset-specific
  estimate                available and justified 

  No-show outcome         Binary target           `0` or `1`
  -----------------------------------------------------------------------

**Identifiers:** Patient and appointment IDs are useful for joining
records and auditing, but should not automatically be treated as
predictive features. They can cause memorization or leakage.

**Sensitive attributes:** Age, gender, disability, socioeconomic
proxies, and other sensitive or potentially sensitive variables require
careful legal, ethical, and fairness review. Use only when justified,
permitted, and evaluated for disparate impact.

## 7. Prediction timing and data leakage

The product must define exactly when a prediction is made.

Possible prediction points include:

-   **At booking:** Use only information available when the appointment
    is created.
-   **Before the appointment:** A later refreshed prediction may use
    additional information that became available by that time.

Do not mix these prediction tasks without clearly distinguishing them.

Examples of leakage to avoid:

-   Using the final attendance status as an input.
-   Using a cancellation or check-in event that occurs after the
    prediction time.
-   Using a reminder response that had not yet happened at prediction
    time.
-   Using future appointment changes or post-appointment notes.
-   Calculating historical features using records from after the
    prediction timestamp.

For every prediction, retain the prediction timestamp and the feature
snapshot or equivalent audit information.

## 8. Datasets

Use the following public datasets as research and evaluation candidates.
Review their licenses, data dictionaries, collection context, label
definitions, and permitted use before incorporating them into a product.

### Dataset 1 --- Medical Appointment No Shows (Brazil)

**Recommended primary research dataset**

-   Approximately 110,527 appointment records.
-   Commonly used for appointment no-show classification.
-   Includes appointment and patient-related fields.
-   Target field: `No-show` in the commonly distributed version.

Link: https://www.kaggle.com/datasets/joniarroba/noshowappointments

### Dataset 2 --- Medical appointments no-show (Mendeley Data)

**Candidate for external validation**

-   A separate medical appointment dataset associated with a
    rehabilitation clinic.
-   Reported to contain 49,593 records and cover 2016--2022.
-   Includes additional contextual information; verify the current data
    dictionary and exact fields.

Link: https://data.mendeley.com/datasets/wm6w2fvkfj/1

### Dataset 3 --- University Medical Center Utrecht No-Show Dataset

**Research and data-structure reference**

-   Documentation describes appointment data from 2015--2024.
-   Useful for understanding a more recent healthcare operational data
    context and FHIR-inspired structure.
-   Check the documentation for access conditions, availability, and
    whether the data can be downloaded for the intended use.

Link: https://umcu-digital-health.github.io/No_Show/dataset_card/

### Dataset use recommendation

  -----------------------------------------------------------------------
  Dataset                             Intended role
  ----------------------------------- -----------------------------------
  Brazil Kaggle dataset               Initial model development and
                                      internal validation

  Mendeley dataset                    Candidate independent/external
                                      validation, after feature and label
                                      compatibility checks

  Utrecht documentation/data          Additional research reference and
                                      possible validation source, subject
                                      to access and compatibility
  -----------------------------------------------------------------------

Do not assume that datasets are directly interchangeable. They may
differ in patient populations, appointment types, outcome definitions,
collection periods, and feature availability. A model that performs well
on one dataset may not generalize to another or to Indian hospitals.

## 9. Validation strategy

Use three complementary levels of validation.

### A. Internal validation

Split the primary dataset into training, validation, and test
partitions. Prefer a time-based split when dates support it, so the test
set better represents future use. Keep records from the same patient
grouped where appropriate to reduce patient-level leakage.

### B. External validation

Evaluate on a genuinely separate dataset only after mapping compatible
features and aligning outcome definitions. Report missing or
incompatible fields rather than silently filling them with assumptions.

### C. Local real-world validation

Before operational deployment, evaluate on appropriately governed data
from the target hospital or clinic. Measure performance across relevant
departments, patient groups, and time periods.

### Recommended evaluation metrics

  -----------------------------------------------------------------------
  Metric                              What it tells the team
  ----------------------------------- -----------------------------------
  ROC-AUC                             Overall ability to rank no-show and
                                      attendance cases

  PR-AUC                              Performance on the no-show class,
                                      especially when classes are
                                      imbalanced

  Precision                           Of appointments flagged, how many
                                      were actually no-shows

  Recall                              Of actual no-shows, how many were
                                      identified

  F1-score                            Balance between precision and
                                      recall

  Calibration                         Whether predicted probabilities
                                      match observed frequencies

  Confusion matrix                    Counts of correct and incorrect
                                      classifications at a chosen
                                      threshold
  -----------------------------------------------------------------------

Do not use accuracy as the only success metric. Select operating
thresholds based on the practical cost of missed no-shows, unnecessary
outreach, staff capacity, and patient experience.

## 10. Product interface requirements

The appointment screen should clearly separate the appointment's actual
status from the model's estimate.

Suggested fields:

  UI field                 Example
  ------------------------ --------------------
  Appointment status       Booked
  Predicted no-show risk   High
  Estimated probability    72%
  Prediction generated     10 Dec 2026, 10:00
  Model version            `no-show-v1`
  Suggested action         Confirmation call
  Outreach status          Not contacted
  Actual outcome           Pending

### Important UI rules

-   Never display a prediction as a confirmed future event.
-   Label the value as an estimate or risk, not as a fact.
-   Keep `Appointment status` and `Predicted risk` as separate fields.
-   Show the prediction timestamp and model version.
-   Restrict access to authorized roles.
-   Allow staff to record outreach and patient responses.
-   Do not expose risk labels unnecessarily to patients or use
    stigmatizing language.
-   Provide a way for staff to correct inaccurate appointment or outcome
    data.

## 11. Safety, privacy, and governance

-   A risk score must never automatically cancel, block, or deny an
    appointment.
-   A high-risk score must not reduce a patient's access to care.
-   Keep the patient able to attend unless the appointment is changed
    through the normal process.
-   Use patient data only under appropriate legal authority, consent or
    other applicable basis, and organizational policy.
-   Apply role-based access, audit logging, retention controls, and
    secure data handling.
-   Evaluate model performance and outreach rates across relevant
    patient groups.
-   Review false positives and false negatives with clinic operations
    and appropriate clinical/governance stakeholders.
-   Monitor changes in patient mix, appointment processes, and model
    calibration.
-   Provide a human review and override process.
-   Follow applicable Indian data protection, health-record, and
    institutional requirements before real-world deployment.

## 12. Success criteria for the product

The model should be judged on more than its classification score. Track
whether it:

-   Helps staff reach patients who need reminders.
-   Improves attendance or reduces avoidable missed appointments without
    harming access.
-   Uses staff time efficiently.
-   Produces well-calibrated risk estimates.
-   Performs consistently across clinics and relevant patient groups.
-   Remains reliable as workflows and patient populations change.
-   Preserves patient trust and privacy.

A pilot should compare outcomes with a suitable baseline or control
approach. Do not claim that the model reduces no-shows until this has
been demonstrated in the target setting.

## 13. Scope summary

**Build this as three connected but independent product capabilities:**

1.  **Appointment Management** --- owns booking, cancellation,
    attendance, and rescheduling.
2.  **No-Show Prediction** --- estimates risk and records model outputs.
3.  **Patient Communication** --- manages reminders, confirmation
    requests, and outreach records.

The model informs the second and third capabilities; it does not control
appointment eligibility or status.

------------------------------------------------------------------------

**Final product principle:** Every patient with a valid appointment
keeps that appointment. The ML model helps the hospital offer timely
reminders and improve operations; it does not decide whether the patient
is allowed to attend.
