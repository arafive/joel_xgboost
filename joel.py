
import numpy as np
import pandas as pd
import itertools as it
import matplotlib.pyplot as plt

work_dir = '/home/daniele/Altro/Joel'
data = pd.read_excel(f'{work_dir}/Mean_velocity_blade_passage_quad1_C5_2022.xlsx', index_col=0, sheet_name='Mean')

combo_coord = list(it.product(data.columns.to_list(), data.index.to_list()))

df = pd.DataFrame(np.nan, index=range(len(combo_coord)), columns=['x','y','z'])
for combo in combo_coord:
    ind = combo_coord.index(combo)
    df.loc[ind,'x'] = combo[0]
    df.loc[ind,'y'] = combo[1]
    df.loc[ind,'z'] = data.loc[combo[0], combo[1]]

df = df.dropna()
df = df.reset_index(drop=True)

# Valori sulla diagonale
df_diag = data.values
diag = np.diag(df_diag)

# Plot
# plt.imshow(data)
# plt.colorbar()
# plt.show()
# plt.close()

# Valori più vicini
new_punti_orig = pd.read_csv(f'{work_dir}/radial_zD_02125_U.xy', sep='\t', header=None)

new_punti = new_punti_orig.loc[:,[0,1]]
new_punti['closest_value'] = np.nan 
new_punti.columns = ['new_x','new_y', 'closest_value']

old_punti = pd.DataFrame(combo_coord, columns=['x','y'])

def find_closest(df, lat, lon):
    dist = (df['x'] - lat).abs() + (df['y'] - lon).abs()
    return df.loc[dist.idxmin()]

new_punti_nan = new_punti.copy()
for i in range(len(new_punti)): # per tutta la matrice anche con i nan
    closest = find_closest(old_punti, new_punti_nan.loc[i,'new_x'], new_punti_nan.loc[i,'new_y'])
    new_punti_nan.loc[i, 'closest_value'] = data.loc[closest['x'], closest['y']]
    print(f"new     -> {new_punti_nan.loc[i,'new_x']}, {new_punti_nan.loc[i,'new_y']}")
    print(f"closest -> {closest['x']}, {closest['y']}")

new_punti_value = new_punti.copy()
for i in range(len(new_punti)): # solo per i punti con i valori
    closest = find_closest(df, new_punti_value.loc[i,'new_x'], new_punti_value.loc[i,'new_y'])
    new_punti_value.loc[i, 'closest_value'] = data.loc[closest['x'], closest['y']]
    print(f"new     -> {new_punti_value.loc[i,'new_x'], new_punti_value.loc[i,'new_y']}")
    print(f"closest -> {closest['x']}, {closest['y']}")
    
# new_punti_value.to_csv(f'{work_dir}/new_punti_value.csv', index=False, mode='w')
