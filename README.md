ML Decision tree model => classification tree (discrete data and categorical nodes) and Regression tree ( continous data and numeric nodes)

classificationtree.py for classification tree, root node have the dataset, split happens based on gini impurity, (we also have entropy based on that also we can split)
         and max_depth property is the total levels in the tree.

regressiontree.py for regression tree, this is numeric, split happens based on variance/ Mean squared error (MSE) the error should be reduced in the consequtive splits of nodes.

This is simple example to understand the Decision tree model using scikit learn package.
