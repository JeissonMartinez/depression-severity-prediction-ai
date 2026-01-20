import pandas as pd

feature_list = [
    {
        'feature_name': 'sex',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Basic_Profile',
        'definition': 'Participant\'s sex',
        'type': 'Qualitative Nominal',
        'range/values': '0: Female, 1: Male, 2: Other'
    },
    {
        'feature_name': 'birthyear',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Basic_Profile',
        'definition': 'Participant\'s year of birth',
        'type': 'Quantitative Discrete',
        'range/values': '1940 - 2000'
    },
    {
        'feature_name': 'educ',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Basic_Profile',
        'definition': 'Education level ordered from lowest to highest',
        'type': 'Qualitative Ordinal',
        'range/values': '0 - 6 (Higher value indicates higher education level)'
    },
    {
        'feature_name': 'race_white',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Race',
        'definition': 'White or American',
        'type': 'Qualitative Nominal',
        'range/values': 'True (1): Yes, False (0): No'
    },
    {
        'feature_name': 'race_black',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Race',
        'definition': 'Black or African American',
        'type': 'Qualitative Nominal',
        'range/values': 'True (1): Yes, False (0): No'
    },
    {
        'feature_name': 'race_hispanic',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Race',
        'definition': 'Hispanic or Latino',
        'type': 'Qualitative Nominal',
        'range/values': 'True (1): Yes, False (0): No'
    },
    {
        'feature_name': 'race_asian',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Race',
        'definition': 'Asian',
        'type': 'Qualitative Nominal',
        'range/values': 'True (1): Yes, False (0): No'
    },
    {
        'feature_name': 'race_other',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Race',
        'definition': 'Other races',
        'type': 'Qualitative Nominal',
        'range/values': 'True (1): Yes, False (0): No'
    },
    {
        'feature_name': 'height',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Physical',
        'definition': 'Participant\'s height',
        'type': 'Quantitative Continuous',
        'range/values': '48.5 - 81.0 (Inches)'
    },
    {
        'feature_name': 'weight',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Physical',
        'definition': 'Participant\'s weight',
        'type': 'Quantitative Continuous',
        'range/values': '2.0 - 490.0 (Lbs)'
    },
    {
        'feature_name': 'bmi',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Physical',
        'definition': 'Body Mass Index calculated from height and weight',
        'type': 'Quantitative Continuous',
        'range/values': '17.19 - 55.78 (Calculated Index)'
    },
    {
        'feature_name': 'pregnant',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Physical',
        'definition': 'Pregnancy status at baseline',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'birth',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Physical',
        'definition': 'Gave birth in the past year',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'insurance',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Socioeconomic',
        'definition': 'Has health insurance',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'money',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Socioeconomic',
        'definition': 'Sufficiency of money in the past month',
        'type': 'Qualitative Ordinal',
        'range/values': '0 - 4 (Higher value indicates worse financial situation)'
    },
    {
        'feature_name': 'money_assistance',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Socioeconomic',
        'definition': 'Received government financial assistance in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'household',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Socioeconomic',
        'definition': 'Number of individuals in the household',
        'type': 'Quantitative Discrete',
        'range/values': '0 - 8 (Members)'
    },
    {
        'feature_name': 'trauma',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Experienced physical injury in the past year',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'comorbid_cancer',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Previous diagnosis of cancer',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'comorbid_diabetes_typ1',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Previous diagnosis of Type 1 Diabetes',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'comorbid_diabetes_typ2',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Previous diagnosis of Type 2 Diabetes',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'comorbid_gout',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Previous diagnosis of Gout or Inflammatory Arthritis',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'comorbid_migraines',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Previous diagnosis of Migraines',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'comorbid_ms',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Previous diagnosis of Multiple Sclerosis',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'comorbid_osteoporosis',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Previous diagnosis of Osteoporosis',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'comorbid_neuropathic',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Count of previous neuropathic diagnoses (Fibromyalgia, Peripheral, Central)',
        'type': 'Quantitative Discrete',
        'range/values': '0 - 3 (Count of conditions)'
    },
    {
        'feature_name': 'comorbid_arthritis',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Count of previous arthritis diagnoses (Osteoarthritis, Rheumatoid)',
        'type': 'Quantitative Discrete',
        'range/values': '0 - 2 (Count of conditions)'
    },
    {
        'feature_name': 'num_migraine_days',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Average monthly migraine days grouped by severity',
        'type': 'Qualitative Ordinal',
        'range/values': '0 - 5 (Severity categories)'
    },
    {
        'feature_name': 'meds_migraine',
        'category': 'Demographic',
        'subcategory': 'Static',
        'theme': 'Medical_History',
        'definition': 'Prescribed medication for migraines',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'med_start',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Medication',
        'definition': 'Started a new medication in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'med_stop',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Medication',
        'definition': 'Stopped or discontinued a medication in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'med_dose',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Medication',
        'definition': 'Changed the dose of a medication in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'nonmed_start',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Therapy',
        'definition': 'Started a new non-pharmacological therapy in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'nonmed_stop',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Therapy',
        'definition': 'Stopped or discontinued a non-pharmacological therapy in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'med_nonmed_dnu',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Therapy',
        'definition': 'Uses neither medication nor non-pharmacological therapy',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'life_meditation',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Lifestyle',
        'definition': 'Started meditation or relaxation techniques in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'life_stress',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Lifestyle',
        'definition': 'Took action to reduce stress in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'life_activity_eating',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Lifestyle',
        'definition': 'Increased physical activity or improved eating habits in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'life_red_stop_alcoh',
        'category': 'Demographic',
        'subcategory': 'Dynamic',
        'theme': 'Lifestyle',
        'definition': 'Reduced or stopped alcohol consumption in the past month',
        'type': 'Qualitative Nominal',
        'range/values': '1: Yes, 0: No'
    },
    {
        'feature_name': 'sleep_asleep_weekday_mean',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Basic_Habits',
        'definition': 'Average minutes asleep on weekdays. Indicates the quota of actual rest during the work/academic routine.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1085.0 (Minutes)'
    },
    {
        'feature_name': 'sleep_asleep_weekend_mean',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Basic_Habits',
        'definition': 'Average minutes asleep on weekends. Indicates potential sleep recovery, common in chronic deprivation.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1250.0 (Minutes)'
    },
    {
        'feature_name': 'sleep_in_bed_weekday_mean',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Basic_Habits',
        'definition': 'Average minutes spent in bed on weekdays. Includes time attempting to sleep or lying down (potential apathy).',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1085.0 (Minutes)'
    },
    {
        'feature_name': 'sleep_in_bed_weekend_mean',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Basic_Habits',
        'definition': 'Average minutes spent in bed on weekends. Evaluates if the bed is used as a refuge during free time.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1400.0 (Minutes)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed_weekday_mean',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Basic_Habits',
        'definition': 'Sleep efficiency ratio on weekdays (Time Asleep / Time In Bed). A low ratio suggests insomnia.',
        'type': 'Quantitative Continuous',
        'range/values': '0.09 - 1.0 (Ratio)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed_weekend_mean',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Basic_Habits',
        'definition': 'Sleep efficiency ratio on weekends (Time Asleep / Time In Bed). Evaluates if sleep quality changes without external pressure.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1.0 (Ratio)'
    },
    {
        'feature_name': 'sleep_in_bed_iqr',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Rhythm',
        'definition': 'Variability (interquartile range) of time spent in bed. Measures inconsistency in bedtime schedules.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 764.75 (Minutes)'
    },
    {
        'feature_name': 'sleep_asleep_iqr',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Rhythm',
        'definition': 'Variability (interquartile range) of actual time asleep. High variability indicates unregulated circadian rhythms, typical in depressive episodes.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 714.75 (Minutes)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed_iqr',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Rhythm',
        'definition': 'Variability (interquartile range) of sleep efficiency. Indicates fluctuating sleep quality (mixing good nights with insomnia).',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 0.51 (Ratio)'
    },
    {
        'feature_name': 'sleep_main_start_hour_adj_median',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Synchronization',
        'definition': 'Median of the adjusted sleep start hour. Identifies if the patient is a "night owl". The adjustment (e.g., 4am = 28) facilitates mathematical calculation.',
        'type': 'Quantitative Continuous',
        'range/values': '12.0 - 35.0 (Adjusted Hours)'
    },
    {
        'feature_name': 'sleep_main_start_hour_adj_iqr',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Synchronization',
        'definition': 'Variability (interquartile range) of the sleep start hour. Measures consistency of bedtime schedules (chaotic vs. consistent).',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 22.0 (Hours)'
    },
    {
        'feature_name': 'sleep_main_start_hour_adj_range',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Synchronization',
        'definition': 'Range (difference between latest and earliest) of the sleep start hour. Measures the extent ("ceiling") of schedule disorganization.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 4.0 (Hours)'
    },
    {
        'feature_name': 'sleep__hypersomnia_count_',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Indicators',
        'definition': 'Frequency of hypersomnia episodes (>10h sleep). Typical of atypical depression where the patient "escapes" reality by oversleeping.',
        'type': 'Quantitative Discrete',
        'range/values': '0 - 7 (Count of episodes)'
    },
    {
        'feature_name': 'sleep__hyposomnia_count_',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Indicators',
        'definition': 'Frequency of hyposomnia episodes (<5h sleep). Marker of anxiety or melancholic depression indicating a state of hyperarousal.',
        'type': 'Quantitative Discrete',
        'range/values': '0 - 7 (Count of episodes)'
    },
    {
        'feature_name': 'sleep_asleep_mean_recent',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Indicators',
        'definition': 'Average minutes asleep over the last 4 days. Captures sudden changes in the past week that could predict imminent worsening.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1200.0 (Minutes)'
    },
    {
        'feature_name': 'sleep_in_bed_mean_recent',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Indicators',
        'definition': 'Average minutes spent in bed over the last 4 days. Evaluates if the patient has recently started spending more time bedbound.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1260.0 (Minutes)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed_mean_recent',
        'category': 'Sleep',
        'subcategory': 'Statistics',
        'theme': 'Indicators',
        'definition': 'Recent sleep efficiency ratio (last 4 days). Detects if sleep quality has plummeted in the days prior to evaluation.',
        'type': 'Quantitative Continuous',
        'range/values': '0.09 - 1.0 (Ratio)'
    },
    {
        'feature_name': 'sleep__main_start_hour_adj__score',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Start_Hour',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of adjusted main sleep start hour measured over the full month. Low scores may indicate chaotic circadian rhythms. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-4.44e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_start_hour_adj__intercept',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Start_Hour',
        'definition': 'Intercept (b) representing the estimated baseline value of adjusted main sleep start hour measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-5.88 - 6.06 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_start_hour_adj__coeff',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Start_Hour',
        'definition': 'Slope (m) representing the rate/direction of change in adjusted main sleep start hour measured over the full month. Positive value indicates later bedtime (phase delay), negative indicates earlier bedtime. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.74 - 0.76 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_start_hour_adj__score_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Start_Hour',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of adjusted main sleep start hour measured over the 8-14 days prior to PHQ-9. Low scores may indicate chaotic circadian rhythms. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-4.44e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_start_hour_adj__intercept_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Start_Hour',
        'definition': 'Intercept (b) representing the estimated baseline value of adjusted main sleep start hour measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-5.52 - 6.49 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_start_hour_adj__coeff_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Start_Hour',
        'definition': 'Slope (m) representing the rate/direction of change in adjusted main sleep start hour measured over the 8-14 days prior to PHQ-9. Positive value indicates later bedtime (phase delay), negative indicates earlier bedtime. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.67 - 1.74 (Scaled)'
    },
    {
        'feature_name': 'sleep__nap_count__score',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Nap_Count',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of daily nap count measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-6.66e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__nap_count__intercept',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Nap_Count',
        'definition': 'Intercept (b) representing the estimated baseline value of daily nap count measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.68 - 6.38 (Scaled)'
    },
    {
        'feature_name': 'sleep__nap_count__coeff',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Nap_Count',
        'definition': 'Slope (m) representing the rate/direction of change in daily nap count measured over the full month. Negative value indicates fewer naps (better regulation), positive indicates more naps (fatigue/escape). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.53 - 0.59 (Scaled)'
    },
    {
        'feature_name': 'sleep__nap_count__score_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Nap_Count',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of daily nap count measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-4.44 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__nap_count__intercept_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Nap_Count',
        'definition': 'Intercept (b) representing the estimated baseline value of daily nap count measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.87 - 5.91 (Scaled)'
    },
    {
        'feature_name': 'sleep__nap_count__coeff_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Nap_Count',
        'definition': 'Slope (m) representing the rate/direction of change in daily nap count measured over the 8-14 days prior to PHQ-9. Negative value indicates fewer naps (better regulation), positive indicates more naps (fatigue/escape). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.96 - 1.05 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_asleep_minutes__score',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_Asleep_Minutes',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of total time asleep (excluding time in bed awake) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_asleep_minutes__intercept',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_Asleep_Minutes',
        'definition': 'Intercept (b) representing the estimated baseline value of total time asleep measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.81 - 4.55 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_asleep_minutes__coeff',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_Asleep_Minutes',
        'definition': 'Slope (m) representing the rate/direction of change in total time asleep measured over the full month. Negative value indicates less sleep (possible insomnia), positive indicates more sleep (possible hypersomnia/recovery). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.54 - 0.39 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_asleep_minutes__score_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_Asleep_Minutes',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of total time asleep (excluding time in bed awake) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_asleep_minutes__intercept_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_Asleep_Minutes',
        'definition': 'Intercept (b) representing the estimated baseline value of total time asleep measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.93 - 4.43 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_asleep_minutes__coeff_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_Asleep_Minutes',
        'definition': 'Slope (m) representing the rate/direction of change in total time asleep measured over the 8-14 days prior to PHQ-9. Negative value indicates less sleep (possible insomnia), positive indicates more sleep (possible hypersomnia/recovery). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.09 - 0.85 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_efficiency__score',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Efficiency',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of main sleep efficiency measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_efficiency__intercept',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Efficiency',
        'definition': 'Intercept (b) representing the estimated baseline value of main sleep efficiency measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-5.37 - 1.42 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_efficiency__coeff',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Efficiency',
        'definition': 'Slope (m) representing the rate/direction of change in main sleep efficiency measured over the full month. Positive value indicates more compact/restorative sleep, negative indicates efficiency drops (more time awake in bed). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.42 - 0.50 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_efficiency__score_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Efficiency',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of main sleep efficiency measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-8.88e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_efficiency__intercept_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Efficiency',
        'definition': 'Intercept (b) representing the estimated baseline value of main sleep efficiency measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-5.27 - 1.66 (Scaled)'
    },
    {
        'feature_name': 'sleep__main_efficiency__coeff_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Main_Efficiency',
        'definition': 'Slope (m) representing the rate/direction of change in main sleep efficiency measured over the 8-14 days prior to PHQ-9. Positive value indicates more compact/restorative sleep, negative indicates efficiency drops (more time awake in bed). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.75 - 0.87 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake__sum__score',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of total minutes awake after sleep onset (WASO) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake__sum__intercept',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of total minutes awake after sleep onset (WASO) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.41 - 7.04 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake__sum__coeff',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in total minutes awake after sleep onset (WASO) measured over the full month. Positive value indicates sleep is becoming more interrupted (worse quality), negative indicates fewer interruptions. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.42 - 0.61 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake__sum__score_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of total minutes awake after sleep onset (WASO) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-8.88e-16 - 0.98 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake__sum__intercept_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of total minutes awake after sleep onset (WASO) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.68 - 6.83 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake__sum__coeff_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in total minutes awake after sleep onset (WASO) measured over the 8-14 days prior to PHQ-9. Positive value indicates sleep is becoming more interrupted (worse quality), negative indicates fewer interruptions. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.16 - 0.83 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_in_bed_minutes__score',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_In_Bed_Minutes',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of total time spent in bed (regardless of sleep state) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_in_bed_minutes__intercept',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_In_Bed_Minutes',
        'definition': 'Intercept (b) representing the estimated baseline value of total time spent in bed measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.95 - 4.70 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_in_bed_minutes__coeff',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_In_Bed_Minutes',
        'definition': 'Slope (m) representing the rate/direction of change in total time spent in bed measured over the full month. Positive value indicates increasing time in bed (potential clinophilia if sleep decreases), negative indicates decreasing time in bed. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.54 - 0.39 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_in_bed_minutes__score_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_In_Bed_Minutes',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of total time spent in bed (regardless of sleep state) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_in_bed_minutes__intercept_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_In_Bed_Minutes',
        'definition': 'Intercept (b) representing the estimated baseline value of total time spent in bed measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.06 - 4.17 (Scaled)'
    },
    {
        'feature_name': 'sleep__total_in_bed_minutes__coeff_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Total_In_Bed_Minutes',
        'definition': 'Slope (m) representing the rate/direction of change in total time spent in bed measured over the 8-14 days prior to PHQ-9. Positive value indicates increasing time in bed (potential clinophilia if sleep decreases), negative indicates decreasing time in bed. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.04 - 0.85 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake_regions__countDistinct__score',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Regions_Count',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of the count of distinct awakening events (sleep fragmentation) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake_regions__countDistinct__intercept',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Regions_Count',
        'definition': 'Intercept (b) representing the estimated baseline value of the count of distinct awakening events measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.51 - 5.09 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake_regions__countDistinct__coeff',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Regions_Count',
        'definition': 'Slope (m) representing the rate/direction of change in the count of distinct awakening events measured over the full month. Positive value indicates increased fragmentation (more micro-awakenings, reduced REM), negative indicates more continuous sleep. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.42 - 0.64 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake_regions__countDistinct__score_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Regions_Count',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of the count of distinct awakening events (sleep fragmentation) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-4.44e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake_regions__countDistinct__intercept_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Regions_Count',
        'definition': 'Intercept (b) representing the estimated baseline value of the count of distinct awakening events measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.61 - 5.56 (Scaled)'
    },
    {
        'feature_name': 'sleep__awake_regions__countDistinct__coeff_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Regions_Count',
        'definition': 'Slope (m) representing the rate/direction of change in the count of distinct awakening events measured over the 8-14 days prior to PHQ-9. Positive value indicates increased fragmentation (more micro-awakenings, reduced REM), negative indicates more continuous sleep. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.10 - 0.87 (Scaled)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed__score',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Ratio_Asleep_In_Bed',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of the sleep efficiency ratio (Time Asleep / Time In Bed) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed__intercept',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Ratio_Asleep_In_Bed',
        'definition': 'Intercept (b) representing the estimated baseline value of the sleep efficiency ratio (healthy adults ~0.85) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-5.23 - 1.42 (Scaled)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed__coeff',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Ratio_Asleep_In_Bed',
        'definition': 'Slope (m) representing the rate/direction of change in sleep efficiency ratio measured over the full month. Positive value indicates improving efficiency, negative indicates declining efficiency. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.42 - 0.49 (Scaled)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed__score_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Ratio_Asleep_In_Bed',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of the sleep efficiency ratio (Time Asleep / Time In Bed) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed__intercept_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Ratio_Asleep_In_Bed',
        'definition': 'Intercept (b) representing the estimated baseline value of the sleep efficiency ratio (healthy adults ~0.85) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-5.53 - 1.83 (Scaled)'
    },
    {
        'feature_name': 'sleep_ratio_asleep_in_bed__coeff_',
        'category': 'Sleep',
        'subcategory': 'Linear_Regression',
        'theme': 'Ratio_Asleep_In_Bed',
        'definition': 'Slope (m) representing the rate/direction of change in sleep efficiency ratio measured over the 8-14 days prior to PHQ-9. Positive value indicates improving efficiency, negative indicates declining efficiency. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.74 - 0.80 (Scaled)'
    },
    {
        'feature_name': 'steps_mvpa_sum_recent',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Capacity_Intensity',
        'definition': 'Total minutes of moderate-to-vigorous physical activity (MVPA) in the last 4 days. Reflects capacity for heart-rate elevating activities, vital for mood regulation.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1805.0 (Minutes)'
    },
    {
        'feature_name': 'steps_lpa_sum_recent',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Capacity_Intensity',
        'definition': 'Total minutes of light physical activity (LPA) in the last 4 days. Measures daily basal movement; a marked decrease indicates lethargy or potential bed confinement.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 2553.0 (Minutes)'
    },
    {
        'feature_name': 'steps_awake_mean',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Capacity_Intensity',
        'definition': 'Average steps taken while awake. Provides the baseline for general mobility and daily physical activation level.',
        'type': 'Quantitative Continuous',
        'range/values': '49.29 - 52048.93 (Steps)'
    },
    {
        'feature_name': 'steps_awake_sum_iqr',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Stability_Routine',
        'definition': 'Variability (interquartile range) of total daily steps. High variability suggests behavioral instability (days of high activity followed by crashes).',
        'type': 'Quantitative Continuous',
        'range/values': '29.5 - 36820.5 (Steps)'
    },
    {
        'feature_name': 'steps_mvpa_iqr',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Stability_Routine',
        'definition': 'Variability (interquartile range) of moderate-to-vigorous physical activity minutes. Determines if intentional exercise is a solid habit or sporadic event.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 224.0 (Minutes)'
    },
    {
        'feature_name': 'steps_lpa_iqr',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Stability_Routine',
        'definition': 'Variability (interquartile range) of light physical activity minutes. Evaluates the consistency of basal movement required for daily functional tasks.',
        'type': 'Quantitative Continuous',
        'range/values': '1.0 - 589.75 (Minutes)'
    },
    {
        'feature_name': 'steps_rolling_6_median_recent',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Persistence_Alerts',
        'definition': 'Median steps in 6-minute bursts over the last 4 days. Indicates the typical level of "sustained effort" in recent life.',
        'type': 'Quantitative Continuous',
        'range/values': '6.0 - 1966.5 (Steps)'
    },
    {
        'feature_name': 'steps_rolling_6_max_recent',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Persistence_Alerts',
        'definition': 'Maximum steps reached in a 6-minute window over the last 4 days. Measures intensity peaks; low values may indicate "psychomotor flattening".',
        'type': 'Quantitative Continuous',
        'range/values': '6.0 - 2376.0 (Steps)'
    },
    {
        'feature_name': 'steps__active_day_count_',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Persistence_Alerts',
        'definition': 'Count of days with >10,000 steps in the last week. Acts as a positive biomarker of physical health and subjective well-being.',
        'type': 'Quantitative Discrete',
        'range/values': '0 - 7 (Count of days)'
    },
    {
        'feature_name': 'steps__sedentary_day_count_',
        'category': 'Steps',
        'subcategory': 'Statistics',
        'theme': 'Persistence_Alerts',
        'definition': 'Count of days with <5,000 steps in the last week. Clinical red flag predicting anhedonia, fatigue, and social withdrawal.',
        'type': 'Quantitative Discrete',
        'range/values': '0 - 7 (Count of days)'
    },
    {
        'feature_name': 'steps__awake__sum__score',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of total daily steps measured over the full month. High score implies a very marked change (up or down). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '6.10e-12 - 0.92 (Scaled)'
    },
    {
        'feature_name': 'steps__awake__sum__intercept',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of total daily steps measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.26 - 8.60 (Scaled)'
    },
    {
        'feature_name': 'steps__awake__sum__coeff',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in total daily steps measured over the full month. Negative value is a biomarker of progressive fatigue or loss of interest. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.58 - 1.09 (Scaled)'
    },
    {
        'feature_name': 'steps__awake__sum__score_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of total daily steps measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 0.98 (Scaled)'
    },
    {
        'feature_name': 'steps__awake__sum__intercept_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of total daily steps measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.93 - 9.72 (Scaled)'
    },
    {
        'feature_name': 'steps__awake__sum__coeff_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Awake_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in total daily steps measured over the 8-14 days prior to PHQ-9. Negative value is a biomarker of progressive fatigue or loss of interest. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.39 - 1.96 (Scaled)'
    },
    {
        'feature_name': 'steps__rolling_6_sum__max__score',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Rolling_Max',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of maximum step intensity (6-min bursts) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'steps__rolling_6_sum__max__intercept',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Rolling_Max',
        'definition': 'Intercept (b) representing the estimated baseline value of maximum step intensity (6-min bursts) measured over the full month. Represents the initial energy "ceiling". Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.88 - 4.51 (Scaled)'
    },
    {
        'feature_name': 'steps__rolling_6_sum__max__coeff',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Rolling_Max',
        'definition': 'Slope (m) representing the rate/direction of change in maximum step intensity (6-min bursts) measured over the full month. Decrease suggests loss of explosive motor response. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.47 - 0.43 (Scaled)'
    },
    {
        'feature_name': 'steps__rolling_6_sum__max__score_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Rolling_Max',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of maximum step intensity (6-min bursts) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'steps__rolling_6_sum__max__intercept_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Rolling_Max',
        'definition': 'Intercept (b) representing the estimated baseline value of maximum step intensity (6-min bursts) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.62 - 4.73 (Scaled)'
    },
    {
        'feature_name': 'steps__rolling_6_sum__max__coeff_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Rolling_Max',
        'definition': 'Slope (m) representing the rate/direction of change in maximum step intensity (6-min bursts) measured over the 8-14 days prior to PHQ-9. Decrease suggests loss of explosive motor response. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.73 - 1.09 (Scaled)'
    },
    {
        'feature_name': 'steps__mvpa__sum__score',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'MVPA_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of moderate-to-vigorous physical activity (MVPA) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'steps__mvpa__sum__intercept',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'MVPA_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of moderate-to-vigorous physical activity (MVPA) measured over the full month. Indicates prior fitness level. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-6.26 - 19.85 (Scaled)'
    },
    {
        'feature_name': 'steps__mvpa__sum__coeff',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'MVPA_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in moderate-to-vigorous physical activity (MVPA) measured over the full month. Reduction is a strong predictor of depressive relapse. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.09 - 1.60 (Scaled)'
    },
    {
        'feature_name': 'steps__mvpa__sum__score_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'MVPA_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of moderate-to-vigorous physical activity (MVPA) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'steps__mvpa__sum__intercept_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'MVPA_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of moderate-to-vigorous physical activity (MVPA) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.67 - 19.29 (Scaled)'
    },
    {
        'feature_name': 'steps__mvpa__sum__coeff_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'MVPA_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in moderate-to-vigorous physical activity (MVPA) measured over the 8-14 days prior to PHQ-9. Reduction is a strong predictor of depressive relapse. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.74 - 2.10 (Scaled)'
    },
    {
        'feature_name': 'steps__light_activity__sum__score',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Light_Activity_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of light physical activity (daily tasks) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 0.89 (Scaled)'
    },
    {
        'feature_name': 'steps__light_activity__sum__intercept',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Light_Activity_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of light physical activity measured over the full month. Represents functional movement baseline. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.61 - 12.28 (Scaled)'
    },
    {
        'feature_name': 'steps__light_activity__sum__coeff',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Light_Activity_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in light physical activity measured over the full month. Negative value indicates decline in basic household/work tasks. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.73 - 1.21 (Scaled)'
    },
    {
        'feature_name': 'steps__light_activity__sum__score_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Light_Activity_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of light physical activity (daily tasks) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-6.66e-16 - 0.97 (Scaled)'
    },
    {
        'feature_name': 'steps__light_activity__sum__intercept_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Light_Activity_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of light physical activity measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.93 - 23.46 (Scaled)'
    },
    {
        'feature_name': 'steps__light_activity__sum__coeff_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Light_Activity_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in light physical activity measured over the 8-14 days prior to PHQ-9. Negative value indicates decline in basic household/work tasks. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.42 - 2.18 (Scaled)'
    },
    {
        'feature_name': 'steps__not_moving__sum__score',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Not_Moving_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of sedentary/inactive time measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'steps__not_moving__sum__intercept',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Not_Moving_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of sedentary/inactive time measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.53 - 2.80 (Scaled)'
    },
    {
        'feature_name': 'steps__not_moving__sum__coeff',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Not_Moving_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in sedentary/inactive time measured over the full month. Positive value is alarming (increasing immobility). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.40 - 0.37 (Scaled)'
    },
    {
        'feature_name': 'steps__not_moving__sum__score_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Not_Moving_Sum',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of sedentary/inactive time measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '0.0 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'steps__not_moving__sum__intercept_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Not_Moving_Sum',
        'definition': 'Intercept (b) representing the estimated baseline value of sedentary/inactive time measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.51 - 2.02 (Scaled)'
    },
    {
        'feature_name': 'steps__not_moving__sum__coeff_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Not_Moving_Sum',
        'definition': 'Slope (m) representing the rate/direction of change in sedentary/inactive time measured over the 8-14 days prior to PHQ-9. Positive value is alarming (increasing immobility). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.64 - 0.71 (Scaled)'
    },
    {
        'feature_name': 'steps__streaks__countDistinct__score',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Streaks_Count',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of distinct movement streaks (persistence) measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 1.0 (Scaled)'
    },
    {
        'feature_name': 'steps__streaks__countDistinct__intercept',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Streaks_Count',
        'definition': 'Intercept (b) representing the estimated baseline value of distinct movement streaks measured over the full month. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-4.75 - 5.23 (Scaled)'
    },
    {
        'feature_name': 'steps__streaks__countDistinct__coeff',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Streaks_Count',
        'definition': 'Slope (m) representing the rate/direction of change in distinct movement streaks measured over the full month. Decrease suggests loss of capacity to maintain effort (fragmentation). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-0.56 - 0.49 (Scaled)'
    },
    {
        'feature_name': 'steps__streaks__countDistinct__score_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Streaks_Count',
        'definition': 'R^2 goodness-of-fit score indicating the trend consistency of distinct movement streaks (persistence) measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-2.22e-16 - 0.99 (Scaled)'
    },
    {
        'feature_name': 'steps__streaks__countDistinct__intercept_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Streaks_Count',
        'definition': 'Intercept (b) representing the estimated baseline value of distinct movement streaks measured over the 8-14 days prior to PHQ-9. Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-3.87 - 4.53 (Scaled)'
    },
    {
        'feature_name': 'steps__streaks__countDistinct__coeff_',
        'category': 'Steps',
        'subcategory': 'Linear_Regression',
        'theme': 'Streaks_Count',
        'definition': 'Slope (m) representing the rate/direction of change in distinct movement streaks measured over the 8-14 days prior to PHQ-9. Decrease suggests loss of capacity to maintain effort (fragmentation). Values are scaled.',
        'type': 'Quantitative Continuous',
        'range/values': '-1.03 - 0.88 (Scaled)'
    },
    {
        'feature_name': 'phq9_score_start',
        'category': 'PHQ-9',
        'subcategory': 'Score',
        'theme': 'Severity_Score',
        'definition': 'PHQ-9 score at the start of the period. Establishes the patient\'s baseline severity at the beginning of the observation trimester.',
        'type': 'Quantitative Continuous',
        'range/values': '0 - 27'
    },
    {
        'feature_name': 'phq9_score_end',
        'category': 'PHQ-9',
        'subcategory': 'Score',
        'theme': 'Severity_Score',
        'definition': 'PHQ-9 score at the end of the period. Allows evaluation of clinical evolution by comparing current status with the baseline to determine improvement, worsening, or stability of depressive symptoms.',
        'type': 'Quantitative Continuous',
        'range/values': '0 - 27'
    },
    {
        'feature_name': 'phq9_cat_start',
        'category': 'PHQ-9',
        'subcategory': 'Category',
        'theme': 'Severity_Category',
        'definition': 'Severity category at the start. Classifies the patient\'s initial state into one of the 5 severity stages.',
        'type': 'Qualitative Ordinal',
        'range/values': '0 - 5'
    },
    {
        'feature_name': 'phq9_cat_end',
        'category': 'PHQ-9',
        'subcategory': 'Category',
        'theme': 'Severity_Category',
        'definition': 'Severity category at the end. Allows evaluation of whether the patient has shifted clinical categories, determining potential therapeutic plan adjustments.',
        'type': 'Qualitative Ordinal',
        'range/values': '0 - 5'
    }
]


# Gestión de rutas para importar módulos desde fichero 'src'
import sys
import os
project_root = os.path.abspath(os.path.join(os.getcwd(),'..'))
if project_root not in sys.path:
    sys.path.append(project_root)
print(f"Directorio raíz del proyecto añadido: {project_root}")

# Guardar como JSON
df = pd.DataFrame(feature_list)
output_path = os.path.join(project_root, 'Practicas_UNIR_UAZ/data/DictionaryFeatures_detailed.json')
df.to_json(output_path, orient='records', indent=4)
print(f"Archivo JSON guardado en: {output_path}")

# Guardar como CSV
output_path_csv = os.path.join(project_root, 'Practicas_UNIR_UAZ/data/DictionaryFeatures_detailed.csv')
df.to_csv(output_path_csv, index=False)
print(f"Archivo CSV guardado en: {output_path_csv}")
