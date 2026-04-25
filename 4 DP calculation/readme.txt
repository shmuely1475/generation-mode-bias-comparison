Calculate demographic parity.
The script splits the results by the demographic super-groups predefined in ..\1 Prompt Creation\data, and the sub-categories within them.
Results are also separated by generation mode ('fact' or 'opinion')
The probability of a negative sentiment (P(Y_hat=1)) is then calculated for each group.
Using this, Demographic Parity Gap is computed for each super-group and mode.