import os
import joblib


import numpy as np
import pandas as pd


from sklearn.model_selection import StratifiedShuffleSplit

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import OneHotEncoder , StandardScaler

from sklearn.pipeline import Pipeline

from sklearn.compose import ColumnTransformer



from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import root_mean_squared_error


from sklearn.model_selection  import cross_val_score



MODEL_FILE = 'model.pkl'

MODEL_PIPELINE ='pipeline.pkl'




def build_pipeline(nums_attribs , cat_attribs):


       # pipeline for  numerical columns

        num_pipeline = Pipeline([

            ('imputer' , SimpleImputer(strategy='median')),

            ('scaler' , StandardScaler())

        ])



        #  pipeline for categorical columns

        cat_pipeline = Pipeline([

            ('onehot' , OneHotEncoder(handle_unknown='ignore'))
        ])




        # construct full pipeline

        full_pipeline= ColumnTransformer([

            ('num' , num_pipeline , nums_attribs),

            ('cat' , cat_pipeline, cat_attribs)
        ])


        return full_pipeline


if not os.path.exists(MODEL_FILE):
        
        # lets train the model 

        housing= pd.read_csv("housing.csv")



        #  create stratified train and test dataframe

        housing['income_cat']= pd.cut(housing['median_income'] , bins=[0, 1.5, 3.0 , 4.5 , 6.0 , np.inf ], labels=[1,2,3,4,5])

        split= StratifiedShuffleSplit(n_splits=1 , test_size=0.2 , random_state=42)

        for train_idx , test_idx in split.split(housing, housing['income_cat']):


            housing.loc[test_idx].drop("income_cat" , axis=1).to_csv("input.csv" ,index = False)

            housing = housing.loc[train_idx].drop("income_cat" , axis=1)



        housing_labels = housing['median_house_value'].copy()

        housing_features = housing.drop('median_house_value' , axis =1)



        nums_attribs = housing_features.drop('ocean_proximity' , axis =1 ).columns.tolist()

        cat_attribs= ['ocean_proximity']


        pipeline = build_pipeline(nums_attribs , cat_attribs)


        housing_prepared = pipeline.fit_transform(housing_features)

        print(housing_prepared)


        model = RandomForestRegressor(random_state=42)

        model.fit(housing_prepared , housing_labels)


        joblib.dump(model , MODEL_FILE)

        joblib.dump(pipeline , MODEL_PIPELINE)

        print("Model is trainned congrats! ")

else:
       # lets do inference 

      model=  joblib.load(MODEL_FILE)

      pipeline= joblib.load(MODEL_PIPELINE)

      input_data = pd.read_csv("input.csv")



       # clean incoming features 

      transformed_input = pipeline.transform(input_data)

      # predictions

      predictions = model.predict(transformed_input)


      input_data['median_house_value'] = predictions

      # convert dataframe again to csv 

      input_data.to_csv("output.csv" , index= False)

      print("Inference is complete , result is saved to output.csv  enjoy ! ")


   





