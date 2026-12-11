# Use of AI Tools

**CS 6983 final project: Seattle Permit Planner**
Shuhuan Ye, Junzhe Xu, Qi Zhou, Songze Zhu

The course requires full disclosure of how AI was used, and that the team can explain every line of code and every number. We used Claude Code (Anthropic), an AI coding assistant running the Claude Opus model. Commits it helped write are marked "Co-Authored-By: Claude" in the repository. It took part in the following work.

- **Dataset analysis:** reading the official field definitions, comparing the two snapshots to see when each field is filled in, and the exploratory analysis in the report's Data section, including the review-path explanation of the uneven waits.
- **Data preprocessing:** the cleaning script, the rules that remove text added after the outcome, and the feature code with its leakage whitelist.
- **UI design and building:** the layout and charts of the Streamlit app, its code, the script that checks the app against the stored predictions, and the Docker image.
- **Results analysis:** the analysis of validation and test results by segment, the censoring checks and the review-rounds analysis.
- **Report framework and text:** the LaTeX framework of the report, the first draft of its text and tables, the figure script (`report/make_figures.py`), the app screenshot and the revision after the instructor's feedback on our presentation.
- **Other code:** the training, tuning, interval and test scripts, written to the evaluation plan fixed before the test run, and the script that builds the slide deck.

We checked the AI's output in several ways. The cleaning script checks the SHA-256 of the data snapshot on every run. The single test run stores the hash of every script, input and output, together with the evaluation plan written before it. `app/check_app.py` compares the app with the stored predictions. Every number in the report comes from the result files in `reports/` or is printed by the figure script. The team reviewed the AI-written code and text, re-ran the scripts, and takes responsibility for the result; we can explain every line of code and every number.
