'''
Large realistic Indian data pools for payment-receipt generation.

Every list below is synthetic-but-realistic reference data (common
Indian given names/surnames, public bank/UPI formats) — no real
person's personal data is stored. The combinatorial pools (first name
x surname x gender per region, plus randomized UPI suffixes/handles,
mobile-based UPIs and per-bank account lengths) yield well over
1,000 distinct profiles (in practice ~10,000+ name combinations and
millions of UPI/account variants), so consecutive generations
practically always produce fresh receiver/payer data.
'''

# Per-region pools: states/surnames/first names kept region-coherent so
# generated profiles look like they belong to that region.
REGIONAL_NAMES = {
    'North': {
        'states': ['Delhi', 'Punjab', 'Haryana', 'UP', 'Rajasthan',
                   'Himachal', 'Uttarakhand'],
        'surnames': ['Sharma', 'Singh', 'Verma', 'Gupta', 'Agarwal',
                     'Malhotra', 'Kumar', 'Yadav', 'Chauhan', 'Rajput',
                     'Rathore', 'Choudhary', 'Chaudhary', 'Rana',
                     'Gurjar', 'Jat', 'Khanna', 'Kapoor', 'Arora',
                     'Bhatia', 'Sethi', 'Tandon', 'Saxena', 'Srivastava',
                     'Mishra', 'Shukla', 'Pandey', 'Trivedi', 'Dixit',
                     'Awasthi'],
        'first_names_male': ['Rajesh', 'Amit', 'Vikram', 'Rahul',
                             'Suresh', 'Manoj', 'Sanjay', 'Pawan',
                             'Deepak', 'Anil', 'Ajay', 'Vijay', 'Rakesh',
                             'Mukesh', 'Ashok', 'Hemant', 'Rohit',
                             'Mohit', 'Nikhil', 'Akash', 'Vikas',
                             'Harish', 'Gaurav', 'Prateek', 'Aditya',
                             'Varun', 'Kunal', 'Sahil', 'Raman',
                             'Yashpal', 'Bhupinder', 'Gurpreet'],
        'first_names_female': ['Priya', 'Anjali', 'Neha', 'Pooja',
                               'Sunita', 'Meena', 'Kavita', 'Rekha',
                               'Geeta', 'Sonia', 'Ritu', 'Shikha',
                               'Nidhi', 'Shruti', 'Anshu', 'Seema',
                               'Preeti', 'Kanika', 'Sweta', 'Rachna',
                               'Vandana', 'Jyoti', 'Arti', 'Poonam',
                               'Manisha', 'Richa', 'Simran', 'Harpreet',
                               'Gurleen', 'Jaspreet', 'Simar', 'Navdeep'],
    },
    'South': {
        'states': ['Tamil Nadu', 'Karnataka', 'Kerala', 'Andhra pradesh',
                   'Telangana'],
        'surnames': ['Iyer', 'Iyengar', 'Reddy', 'Nair', 'Menon',
                     'Gowda', 'Pillai', 'Rao', 'Krishnan', 'Shetty',
                     'Bhat', 'Kamath', 'Pai', 'Shenoy', 'Acharya',
                     'Murthy', 'Naidu', 'Raju', 'Varma', 'Chari',
                     'Nambiar', 'Warrier', 'Panicker', 'Kurup',
                     'Prabhu', 'Rai', 'Bhandary', 'Upadhyaya', 'Holla',
                     'Rego'],
        'first_names_male': ['Karthik', 'Arun', 'Venkatesh', 'Ramesh',
                             'Mohan', 'Krishna', 'Prasad', 'Murugan',
                             'Ganesh', 'Balaji', 'Srinivas', 'Anand',
                             'Ashwin', 'Aditya', 'Varun', 'Harish',
                             'Manoj', 'Deepak', 'Prakash', 'Ravi',
                             'Sandeep', 'Vijay', 'Ajith', 'Madhu',
                             'Naveen', 'Kiran', 'Sunil', 'Tarun',
                             'Vishal', 'Yashwanth', 'Girish', 'Satish'],
        'first_names_female': ['Lakshmi', 'Parvathi', 'Saraswati',
                               'Meenakshi', 'Kavya', 'Divya', 'Swathi',
                               'Anitha', 'Radha', 'Padma', 'Revathi',
                               'Surekha', 'Sujatha', 'Vani', 'Malathi',
                               'Shobha', 'Renuka', 'Deepa', 'Nalini',
                               'Geetha', 'Kavitha', 'Shruti', 'Thejaswini',
                               'Aishwarya', 'Keerthi', 'Mythili',
                               'Sandhya', 'Poornima', 'Vasudha',
                               'Indira', 'Ranjini', 'Janani'],
    },
    'West': {
        'states': ['Maharashtra', 'Gujarat', 'Goa'],
        'surnames': ['Patil', 'Deshmukh', 'Shah', 'Mehta', 'Joshi',
                     'Desai', 'Kulkarni', 'Pawar', 'Jadhav', 'More',
                     'Shinde', 'Chavan', 'Mane', 'Kadam', 'Bhosale',
                     'Sawant', 'Thakur', 'Nikam', 'Gore', 'Rane',
                     'Kamble', 'Gaikwad', 'Patkar', 'Lele', 'Apte',
                     'Godbole', 'Bhide', 'Ranade', 'Vaidya', 'Kelkar'],
        'first_names_male': ['Sachin', 'Rohit', 'Viraj', 'Nilesh',
                             'Prashant', 'Sandeep', 'Ashish', 'Mahesh',
                             'Prakash', 'Avinash', 'Sunil', 'Vikas',
                             'Nitin', 'Sameer', 'Rahul', 'Amit', 'Ganesh',
                             'Uday', 'Kiran', 'Mandar', 'Omkar',
                             'Pranav', 'Ruturaj', 'Shrikant', 'Vaibhav',
                             'Yogesh', 'Aniket', 'Rushikesh', 'Sanket',
                             'Tejas', 'Jayesh', 'Hardik'],
        'first_names_female': ['Sneha', 'Swati', 'Archana', 'Nisha',
                               'Pallavi', 'Vaishali', 'Jyoti', 'Madhuri',
                               'Urmila', 'Shweta', 'Ashwini', 'Rupali',
                               'Sonali', 'Nikita', 'Tejaswini', 'Manali',
                               'Pranjali', 'Sharmila', 'Kavita', 'Reema',
                               'Divya', 'Pooja', 'Anjali', 'Neha',
                               'Karishma', 'Rutuja', 'Mayuri', 'Sakshi',
                               'Gauri', 'Isha', 'Mrunal', 'Vaishnavi'],
    },
    'East': {
        'states': ['West Bengal', 'Odisha', 'Bihar', 'Jharkhand', 'Assam'],
        'surnames': ['Banerjee', 'Chatterjee', 'Das', 'Ghosh',
                     'Mukherjee', 'Roy', 'Bose', 'Sen', 'Dutta',
                     'Chakraborty', 'Mitra', 'Pal', 'Dey', 'Saha',
                     'Kundu', 'Mandal', 'Sarkar', 'Biswas', 'Chowdhury',
                     'Majumdar', 'Bhattacharya', 'Sengupta',
                     'Mukhopadhyay', 'Samanta', 'Jana', 'Behera',
                     'Mahanta', 'Sahoo', 'Pradhan', 'Mishra'],
        'first_names_male': ['Soumya', 'Debashish', 'Anirban', 'Rajat',
                             'Sourav', 'Arijit', 'Subham', 'Rahul',
                             'Amit', 'Sanjay', 'Bikash', 'Tapas',
                             'Ranjan', 'Pritam', 'Arindam', 'Sandeep',
                             'Rajdeep', 'Indranil', 'Kaushik', 'Prasenjit',
                             'Subrata', 'Ashis', 'Tushar', 'Manoj',
                             'Prakash', 'Deepak', 'Rakesh', 'Santosh',
                             'Bablu', 'Chandan', 'Uttam', 'Bidhan'],
        'first_names_female': ['Srabani', 'Ananya', 'Sohini', 'Riya',
                               'Piya', 'Moumita', 'Sudeshna', 'Kalyani',
                               'Mitali', 'Tumpa', 'Poulami', 'Bidisha',
                               'Madhurima', 'Sayani', 'Rupsa', 'Ishita',
                               'Arpita', 'Bratati', 'Susmita', 'Kakali',
                               'Sarmistha', 'Keya', 'Roshni', 'Anwesha',
                               'Shreyasi', 'Tanusree', 'Mou', 'Priyanka',
                               'Sneha', 'Puja', 'Ankita', 'Deblina'],
    },
    'Central': {
        'states': ['Madhya Pradesh', 'Chhattisgarh'],
        'surnames': ['Tomar', 'Bhadoria', 'Lodhi', 'Kurmi', 'Patel',
                     'Sahu', 'Baghel', 'Chandel', 'Parihar', 'Bundela',
                     'Sen', 'Vishwakarma', 'Patidar', 'Jain', 'Agrawal',
                     'Khandelwal', 'Rajoriya', 'Chouhan', 'Thakur',
                     'Rajput', 'Singh', 'Kumar', 'Yadav', 'Gurjar'],
        'first_names_male': ['Kamlesh', 'Dinesh', 'Lokendra', 'Narendra',
                             'Virendra', 'Dharmendra', 'Jitendra',
                             'Surendra', 'Bhupendra', 'Harish', 'Girish',
                             'Satish', 'Nitin', 'Devendra', 'Rajendra',
                             'Mahendra', 'Yogendra', 'Hitendra',
                             'Praveen', 'Navin', 'Gopal', 'Mohan',
                             'Shankar', 'Brijesh', 'Alok', 'Rohit',
                             'Sandeep', 'Vijay'],
        'first_names_female': ['Kamla', 'Vimla', 'Shanti', 'Savita',
                               'Babita', 'Anita', 'Vinita', 'Sarita',
                               'Lalita', 'Mamta', 'Nirmala', 'Usha',
                               'Asha', 'Lata', 'Tara', 'Maya', 'Kusum',
                               'Phulmati', 'Rambha', 'Sushma', 'Gaura',
                               'Durga', 'Radha', 'Sita', 'Gita',
                               'Rekha', 'Seema', 'Poonam'],
    },
}

# Realistic account-number digit lengths per bank (public formats vary
# slightly by account type; these are the common savings lengths).
BANK_ACCOUNT_LENGTHS = {
    'State Bank of India': 11,
    'HDFC Bank': 14,
    'ICICI Bank': 15,
    'Axis Bank': 15,
    'Kotak Mahindra Bank': 14,
    'Bank of Baroda': 12,
    'Punjab National Bank': 16,
    'Canara Bank': 15,
    'Union Bank of India': 15,
    'Indian Bank': 15,
    'Yes Bank': 15,
    'IDFC First Bank': 11,
    'Federal Bank': 16,
    'RBL Bank': 15,
    'IndusInd Bank': 16,
    'Paytm Payments Bank': 16,
    'Airtel Payments Bank': 16,
    'Jio Payments Bank': 16,
    'Indian Overseas Bank': 15,
    'Central Bank of India': 15,
}


def name_combination_count() -> int:
    '''Distinct (gender, first-name, surname) profiles in the pools.'''
    total = 0
    for region in REGIONAL_NAMES.values():
        surnames = len(region.get('surnames') or [])
        total += surnames * (len(region.get('first_names_male') or [])
                             + len(region.get('first_names_female') or []))
    return total
