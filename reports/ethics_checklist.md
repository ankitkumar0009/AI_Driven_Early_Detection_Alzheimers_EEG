# Ethical, Privacy and Safety Checklist (Section 23.1)

| Question | Response |
| :--- | :--- |
| Is the dataset public or institutionally approved? Is its licence compatible with our use? | Designed for public OpenNeuro `ds004504` (verify licence terms on OpenNeuro prior to redistribution) and locally generated synthetic test recordings. |
| Does the dataset contain direct identifiers? How are they excluded? | Uses pseudonymous participant IDs (e.g., `sub-001`, `SYN-001`). Filenames, plots, and logs avoid direct personal identifiers. |
| Is institutional ethics review needed for our secondary use? | TBD by project lead / supervisor according to institutional guidelines for secondary analysis of public de-identified datasets. |
| Who can access the data and derived files? | Raw and derived EEG files (`data/raw/`, `data/interim/`) are excluded from Git via `.gitignore` and kept read-only locally. |
| How are uploaded files handled in the web app? | Processed in temporary storage or memory, immediately deleted in a `finally` block after inference, and never logged with file contents. |
| Which statements appear on the interface to prevent misuse? | Every screen displays: *"Experimental research output. Not a medical diagnosis."* along with the full responsible-use statement (Section 23.3). |
