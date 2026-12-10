

\# Security Audit – Day 11



\## Security Checks



\- No passwords or API keys are required.

\- Dataset paths are defined using pathlib.

\- Required columns are validated.

\- Missing values are rejected.

\- Patient age is validated.

\- Waiting time is checked for valid ranges.

\- Unknown categories are handled by OneHotEncoder.

\- Model loading must only use trusted model files.



\## Data Privacy



\- Use synthetic demonstration data.

\- Do not commit real patient information.

\- Do not expose patient names or confidential records.



\## File Permissions



\- Keep project files restricted to authorized users.

\- Do not grant unnecessary write permissions.

\- Review files before pushing to GitHub.



\## Limitations



This project uses 10 synthetic demonstration records.

It is not validated for real hospital decisions.



\# Security Audit – Day 11



\## Security Checks



\- No passwords or API keys are required.

\- Dataset paths are defined using pathlib.

\- Required columns are validated.

\- Missing values are rejected.

\- Patient age is validated.

\- Waiting time is checked for valid ranges.

\- Unknown categories are handled by OneHotEncoder.

\- Model loading must only use trusted model files.



\## Data Privacy



\- Use synthetic demonstration data.

\- Do not commit real patient information.

\- Do not expose patient names or confidential records.



\## File Permissions



\- Keep project files restricted to authorized users.

\- Do not grant unnecessary write permissions.

\- Review files before pushing to GitHub.



\## Limitations



This project uses 10 synthetic demonstration records.

It is not validated for real hospital decisions.





\## Day 11 Task 2 - Sentiment Classification Security



\- Uses fictional appointment feedback for educational purposes.

\- Does not require real patient information or protected health information.

\- Rejects empty, whitespace-only, non-string, and oversized feedback.

\- Validates sentiment labels against the allowed categories.

\- Restricts configured file paths to the project directory.

\- Keeps trained `.pkl` model files out of Git.

\- Loads only trusted, locally generated model artifacts. Never load untrusted pickle or Joblib files.

\- Does not use sentiment predictions for medical or clinical decisions.

\- The model achieved 40% accuracy on a small synthetic test split. This is not validated real-world performance.



