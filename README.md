# Using XGBoost to Predict Likelihood of Taking Vaccine using Healthcare Data on AWS

This is a repo that holds a project I worked on where I used data from [DataDriven](https://www.drivendata.org/competitions/66/flu-shot-learning/) to predict the likelihood of someone taking the H1N1 and Flu shot given a set of inputs.


## Background

Vaccination is a key public health measure used to fight infectious diseases. Vaccines provide immunization for individuals, and enough immunization in a community can further reduce the spread of diseases through "herd immunity." Beginning in spring 2009, a pandemic caused by the H1N1 influenza virus, colloquially named "swine flu," swept across the world. Researchers estimate that in the first year, it was responsible for between 151,000 to 575,000 deaths globally.

A vaccine for the H1N1 flu virus became publicly available in October 2009. In late 2009 and early 2010, the United States conducted the National 2009 H1N1 Flu Survey. This phone survey asked respondents whether they had received the H1N1 and seasonal flu vaccines, in conjunction with questions about themselves. These additional questions covered their social, economic, and demographic background, opinions on risks of illness and vaccine effectiveness, and behaviors towards mitigating transmission. A better understanding of how these characteristics are associated with personal vaccination patterns can provide guidance for future public health efforts.

## Methodology

The data was provided to us by DataDriven and we were given the training set features and labels so that we can train the algorithm on and provide useful metrics to test our algorithm on. I also wanted to test out and work within the AWS framework to get cloud computing experience and I was able to use S3 to store the data, EC2 to test my code and then SageMaker to actually train the XGBoost algorithm. 

We performed the following steps to carry out this inference and prediction:

- Performed Data Cleaning and Preparation
    - This involved filling in missing values 
    - Mapping categorical variables to numerical values

- Split the data into testing and training set so that we can assess the accuracy 

# Skills Used

- EC2 experience to perform the EDA and come up with the data cleaning and preparation function.
- Experience with SageMaker to perform the training of XGBoost in a cloud Environment
- Scalable Code: drop in a new dataset with similar feature layout and redo the training and inference. 









