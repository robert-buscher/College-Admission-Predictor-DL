BIG TEN SYNTHETIC ADMISSIONS DATASET
Created December 11, 2026. Random seed: 20261211.

500,000 theoretical students. No real student records, identities, applications,
or admission decisions are included. This is a teaching/simulation dataset.

WHAT IS REAL AND WHAT IS ASSUMED
The school identities, states, 2023 application/admission counts, reported
SAT/ACT percentiles, and test/essay/recommendation consideration codes come from
NCES IPEDS. The overall simulated acceptance share for each school matches its
reported fall 2023 admission share to the nearest single simulated student.
The file is NOT based on fall 2026 policies or an official admissions algorithm.
Fall 2023 is used consistently because that complete federal file was available;
the fall 2024 admissions download returned 404 at retrieval.

All individual attributes, distributions, feature relationships, weights,
residency effects, and decisions are assumptions. Matching an aggregate rate does
not validate individual predictions, subgroup admission rates, the joint outcome
distribution, or school-specific GPA/test profiles. The supplied enrolled-student
SAT/ACT percentiles are reference metadata, not targets matched by the synthetic
admitted population. Enrolled students are not the same group as admitted students.

ROWS AND TARGETS
Each row is one fictional US student with a hypothetical completed application
to EVERY school. Each <school>_accepted value is 1 for a simulated acceptance and
0 for a simulated nonacceptance. There are no nonapplicants, waitlist states, or
enrollment decisions. Do not interpret 0 as 'did not apply.' These common-pool
counterfactuals simplify reality: real schools have different applicant pools,
so applying their aggregate rates to one shared pool is a modeling assumption.

SCHOOLS
Illinois Urbana-Champaign, Indiana Bloomington, Iowa, Maryland College Park,
Michigan Ann Arbor, Michigan State, Minnesota Twin Cities, Nebraska Lincoln,
Northwestern, Ohio State Main Campus, Oregon, Penn State Main Campus, Purdue Main
Campus, Rutgers New Brunswick, UCLA, USC, Washington Seattle, Wisconsin Madison.
Campus scope follows the federal institution identifiers in school_benchmarks.csv.
Big Ten membership reference:
https://bigten.org/mhky/article/blt257197176c07308f/

IN STATE
Each school has its own <school>_in_state column because one student can be
in state for one school and out of state for another. It is a simple home-state
match, not an official tuition-residency determination. Northwestern and USC are
private: their flags mean geographic match only and confer no simulated bonus.
Public schools receive an assumed +0.35 residency score adjustment, not a measured
institution-specific advantage. State sampling is uniform across 50 states + DC,
not population-weighted and not calibrated to real applicant-origin distributions.
No international applicants are generated. Published aggregate rates include
international applicants, a further limitation of the simulation.

TEST OPTIONAL
Keep SAT/ACT numeric. A blank means 'not submitted,' not zero. The categorical
test_submission field explicitly includes 'Test optional'; sat_submitted and
act_submitted provide numeric flags. The chosen submission shares (35% neither,
35% SAT only, 20% ACT only, 10% both) are assumptions, not school statistics.
The 2023 IPEDS file codes Purdue testing as required: students submitting neither
score therefore receive Purdue=0 in this simulation. This reflects that federal
code without modeling exceptions or alternative evidence. Other schools follow
the policy codes in school_benchmarks.csv. UCLA and Washington are coded as not
considering scores in this reference file, so their decisions ignore scores even
when present. This is historical policy modeling, not current application advice.
Current testing requirements may differ, including Ohio State's return to testing.

APPLICATION RATINGS
AP courses interprets the requested 'ao courses' as Advanced Placement courses.
GPA is unweighted. Essay, recommendation and interview scores use an invented
1–10 scale. These are not school-issued rubrics. Recommendations and essays only
enter a school's decision score when IPEDS indicates consideration. Interview
scores are stored but deliberately unused in every decision, because the public
reference file does not establish comparable interview rules or rating scales.
The file does not claim every school requests these materials or interviews.

GENERATION METHOD
Correlated academic ability drives GPA, SAT/ACT and AP counts. Engagement drives
activities, leadership and service. Writing and recommendation ratings correlate
with academic/engagement measures. Income has a small assumed association with
educational opportunity in the synthetic profiles. Gender is independent.
Neither gender nor income has a direct admission-decision coefficient. This
design choice does not establish fairness for real admissions or trained models.

The school decision score combines standardized GPA (weight 2.3), AP courses
(0.40), activities (0.25), leadership (0.22), volunteer hours (0.15), essay (0.35
when considered), recommendation (0.20 when considered), observed test strength
(0.65 when considered), and the stated residency term. Tests use an assumed common
scale, not an official SAT/ACT concordance. A shared normal disturbance and a
school-specific logistic disturbance represent unobserved factors. Eligible
students with the highest simulated scores receive offers until the rounded
published acceptance count for a 500,000-student pool is reached. All weights are
invented, and this ranking/calibration is not a reconstruction of a university's
review process. Decisions vary rather than following hard GPA or score cutoffs.

FILES
big_ten_500000_synthetic_students.csv: main student data and 18 binary targets.
school_benchmarks.csv: actual source counts, policies, score percentiles and
simulated acceptance shares for all 18 schools, including source URLs.
data_dictionary.csv: definitions of every main-file column.
validation_summary.json: checks run after reopening the saved CSV.

PRIMARY SOURCES
NCES IPEDS Admissions, fall 2023:
https://nces.ed.gov/ipeds/datacenter/data/ADM2023.zip
Variable definitions and policy codes:
https://nces.ed.gov/ipeds/datacenter/data/ADM2023_Dict.zip
Institutional directory, 2024 (names, states, institution IDs only):
https://nces.ed.gov/ipeds/datacenter/data/HD2024.zip
https://nces.ed.gov/ipeds/use-the-data
Retrieved December 11, 2026. IPEDS may revise counts in later releases.

USING THE DATA
In pandas: data = pandas.read_csv('big_ten_500000_synthetic_students.csv')
If training one school's classifier, exclude ALL *_accepted columns from the
predictor inputs. Also exclude student_id and is_synthetic. Do not treat the
other schools' decisions as applicant information available before a decision.
Handle missing scores with submission flags and suitable preprocessing, and
split students before fitting preprocessing. A good test score on these data
measures recovery of this simulator, not real admissions prediction accuracy.
The CSV is intentionally larger than a spreadsheet preview and may load slowly
in Excel. The ZIP contains the same complete CSV in compressed form.
