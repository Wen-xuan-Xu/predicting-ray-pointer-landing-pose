# import matplotlib.pyplot as plt
# import numpy as np

# # Define the x-axis (stages or times)
# x= np.linspace(20,100,9)

# # Data for HC-KTM-7
# hc_ktm_values = np.array([37.531937, 20.000718, 13.282571, 10.288544, 8.557234, 7.474248, 6.795944, 6.357127, 6.171167])
# hc_ktm_errors = np.array([28.314304, 17.028424, 11.350977, 8.739305, 7.167117, 6.170919, 5.760299, 5.565590, 5.547319])
# hc_ktm_errors = hc_ktm_errors/3.46

# # Data for Base Line
# base_line_values = np.array([48.233447, 38.620447, 24.776252, 14.219010, 7.953522, 4.770008, 2.932274, 1.859483, 1.534640])
# base_line_errors = np.array([20.099413, 18.349611, 14.264832, 9.359045, 5.230369, 3.169603, 1.800982, 0.971159, 0.846481])
# base_line_errors = base_line_errors/3.46

# # Data for Our-Method
# our_method_values = [33.47182, 15.56628, 8.146306, 5.463812, 4.193212, 3.351052, 2.688764, 2.188946, 2.042046]
# our_method_errors = [4.709327, 2.531714, 0.970499, 0.734502, 0.582695, 0.474932, 0.376583, 0.321091, 0.28247]

# # Create the plot
# plt.figure(figsize=(16, 9))
# plt.errorbar(x, hc_ktm_values, yerr=hc_ktm_errors, label='HC-KTM-7', fmt='-o', capsize=3,color='#B83945')
# plt.errorbar(x, base_line_values, yerr=base_line_errors, label='Base Line', fmt='-o', capsize=3,color='#FBDFE2')
# plt.errorbar(x, our_method_values, yerr=our_method_errors, label='Our-Method', fmt='-o', capsize=3.5,color='#377483')

# #B83945', '#FBDFE2', '#377483'
# # Formatting the plot
# plt.xlabel('Average Accuracy (Degrees)')
# plt.ylabel('Total Progress of Task Percentage (%)')
# plt.yticks(np.linspace(0, 60, 7))
# plt.xticks(np.linspace(20, 100, 9))  # Y-axis from 20% to 100%
# plt.legend()
# plt.grid(True,axis="y")
# plt.show()


import numpy as np
import matplotlib.pyplot as plt

# Defining x-axis labels
x_labels = np.linspace(20, 100, 9)

# Data for each method
hand_values = np.array([31.54066322,17.59997293,9.290035566,5.29224797,3.656748665,2.850688949,2.352086406,2.11526832,2.20344026])
hand_errors = np.array([5.452275645,3.849366258,1.986551259,0.900990496,0.487173992,0.332528214,0.221236703,0.195893599,0.252111937])

hmd_values = np.array([26.94999396,14.99525524,9.168656574,6.825563881,5.932766623,5.513624217,5.22278054,5.100891488,5.114782049])
hmd_errors = np.array([5.281490286,3.045530768,1.50231302,1.026485015,0.90214819,0.928887314,0.938663176,0.938263071,0.938334201])

eye_values = np.array([27.11141188,14.54396285	,8.230094617	,5.589818703	,4.561543899	,4.058772801	,3.707665021	,3.534702777	,3.470836899])
eye_errors = np.array([5.025634636,3.048360243	,1.466423354	,0.96213557,	0.799617115,	0.754781903,	0.741520589,	0.759034991,	0.762452129])

hmd_eye_values = np.array([27.01073778	,14.58125782	,8.305971933	,5.622914323	,4.569068401	,4.069935681	,3.735833224	,3.597259209	,3.551386427])
hmd_eye_errors = np.array([4.988354125,	3.027773998,	1.444124993,	0.912314288	,0.793858218	,0.773843695	,0.762629451,	0.767446572,	0.804265868])

hmd_hand_values = np.array([26.23187607	,13.87071424	,7.541823036	,4.66733402	,3.465609283	,2.789481796,	2.344478799	,2.109793534	,2.121705155])
hmd_hand_errors = np.array([4.942902307	,2.89626176,	1.350269423	,0.630390138	,0.413304779,	0.3292041,	0.273467912,	0.262437721,	0.308567311])

hand_eye_values = np.array([26.80925006,	13.96281467	,7.426727239	,4.588661671	,3.432362592	,2.831037149	,2.408182521,	2.178108758	,2.125463529])
hand_eye_errors = np.array([4.90434374	,2.857844548	,1.299728268	,0.643448965,	0.469956484,	0.404644544	,0.348255643	,0.340888921,	0.371044731])

hmd_hand_eye_values = np.array([26.21129926,	13.66612252	,7.336747652,4.594136573,	3.524876525	,2.958514049	,2.556787225	,2.344041929	,2.292772044])
hmd_hand_eye_errors = np.array([5.220549793,	2.943354702	,1.28307127,	0.548454809	,0.369707544	,0.315990272,	0.248189285	,0.225674655	,0.227239319])

# Plotting
plt.figure(figsize=(10, 6))
plt.errorbar(x_labels, hand_values, yerr=hand_errors, label='Hand', fmt='-o', capsize=3.5, color='#F6C8A8')
plt.errorbar(x_labels, hmd_values, yerr=hmd_errors, label='HMD', fmt='-o', capsize=3.5, color='#E89DA0')
plt.errorbar(x_labels, eye_values, yerr=eye_errors, label='Eye', fmt='-o', capsize=3.5, color='#88CEE6')
plt.errorbar(x_labels, hmd_eye_values, yerr=hmd_eye_errors, label='HMD+Eye', fmt='-o', capsize=3.5, color='#F6C8A8')
plt.errorbar(x_labels, hmd_hand_values, yerr=hmd_hand_errors, label='HMD+Hand', fmt='-o', capsize=3.5, color='#E89DA0')
plt.errorbar(x_labels, hand_eye_values, yerr=hand_eye_errors, label='Hand+Eye', fmt='-o', capsize=3.5, color='#88CEE6')
plt.errorbar(x_labels, hmd_hand_eye_values, yerr=hmd_hand_eye_errors, label='HMD+Hand+Eye', fmt='-o', capsize=3.5, color='grey')

# Formatting the plot
plt.xlabel('Total Progress of Task Percentage (%)',fontsize=28)
plt.ylabel('Average Accuracy (Degrees)',fontsize=28)
plt.yticks(np.linspace(0, 40, 9))
plt.xticks(np.linspace(20, 100, 9))
plt.legend()
plt.grid(True, axis="y")
plt.show()

