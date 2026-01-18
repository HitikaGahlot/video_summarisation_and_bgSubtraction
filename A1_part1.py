import cv2
import numpy as np

#############################################################################################################

# Parameters


reduced_vid_size = (64, 48)

#pca
num_components = 20

# Kmeans
k_clusters = 150
max_itr=100

#############################################################################################################

def pcaOnMat(frame_Mat, target_dims):
    
    
    # FOr the normalization of the data
    frame_Mat_mean = np.mean(frame_Mat, axis=0)
    centered_frame_Mat = frame_Mat - frame_Mat_mean
    
    
    # Calculatig transpsoed mat
    m = centered_frame_Mat.shape[0]
    n = centered_frame_Mat.shape[1]

    transposed_mat = np.zeros((n, m))
    for i in range(m):
        for j in range(n):
            transposed_mat[j][i] = centered_frame_Mat[i][j]



    # Calulating the covariance matrix
    cov_mat = np.dot(transposed_mat, centered_frame_Mat) / (m - 1)

    
    # Getting the eigenvalues and eigenvectors of the cov matrix
    egn_vals, egn_vects = np.linalg.eigh(cov_mat)
    
    
    # Sorting eigenvalues and getting the eigenvectors coresonding to those
    idx = np.argsort(-egn_vals)
    egn_vects = egn_vects[:, idx]
    
    
    
    # Initialize to store the top eigenvectors
    principal_comps = np.zeros((egn_vects.shape[0], target_dims))


    #target dims columns from eigenn vects
    for i in range(egn_vects.shape[0]):
        for j in range(target_dims):
            principal_comps[i][j] = egn_vects[i][j]

    
    # Redcing the matrix to our desired size()
    reduced_mat = np.dot(centered_frame_Mat, principal_comps)
    

    
    return reduced_mat



##################################################################################################################


def k_mean(frame_Mat, k_clstrs,  random_state=100):
    
    np.random.seed(random_state)
    num_points, num_features = frame_Mat.shape
    
    # Randomly initialize the cluster centers
    random_indices = np.random.choice(num_points, k_clstrs, replace=False)
    clstr_centers = frame_Mat[random_indices]


    itr = 0
    
    while itr < max_itr:
        
        # For checking for convergence
        prev_centers = clstr_centers.copy()
        
        
        #  distance calculation from all clusters centers
        dists = np.zeros((num_points, k_clstrs))
        for i in range(num_points):
            for j in range(k_clstrs):
                dist = 0
                for d in range(num_features):
                    dist += (frame_Mat[i][d] - clstr_centers[j][d]) ** 2
                dists[i][j] = dist ** 0.5  
        
        
        
        clstr_labels = np.zeros(num_points, dtype=int)
        
        # Point lables for nearest cluster center
        for i in range(num_points):
            min_dist = dists[i][0]
            min_idx = 0
            for j in range(1, k_clstrs):
                if dists[i][j] < min_dist:
                    min_dist = dists[i][j]
                    min_idx = j
            clstr_labels[i] = min_idx
        
        
        
        # With updates clusters we nee to calulate mean again.
        for i in range(k_clstrs):
            points_in_clstr = []
            for j in range(num_points):
                if clstr_labels[j] == i:
                    points_in_clstr.append(frame_Mat[j])
            
            if len(points_in_clstr) > 0:
                new_cntr = np.zeros(num_features)
                for point in points_in_clstr:
                    for d in range(num_features):
                        new_cntr[d] += point[d]
                clstr_centers[i] = new_cntr / len(points_in_clstr)
        
        
        
        # Step 3: checking convergence 
        converged = True
        for i in range(k_clstrs):
            for d in range(num_features):
                if abs(prev_centers[i][d] - clstr_centers[i][d]) >= 1e-7:
                    converged = False
                    break
            if not converged:
                break
        
        if converged:
            print(f"K-means converged after {itr + 1} iterations")
            break

        itr += 1
        
        
    
    return clstr_centers, clstr_labels



#################################################################################################################



input_vid = "umcp.mpg"
output_vid = "part1.mp4"


# Read video and create frame array
vid = cv2.VideoCapture(input_vid)
vid_frames = []


# we process each frame and process them and make one array to do our operations
while vid.isOpened():
    ret, frame = vid.read()
    if not ret:
        break
    frame_resized = cv2.resize(frame, reduced_vid_size)
    gray_frame = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
    vid_frames.append(gray_frame.flatten())


vid.release()
vid_frames = np.array(vid_frames)
print("Frame array shape:", vid_frames.shape)



# PCA
principal_components = pcaOnMat(vid_frames, num_components)


# K-Means
clstr_cntrs, labels = k_mean(principal_components, k_clusters)


# Select representative frames frpm our k clusters
key_frmIdx = []
for i in range(k_clusters):
    clstr_indices = np.where(labels == i)[0]
    clstr_cntr = clstr_cntrs[i]
    dists = np.linalg.norm(principal_components[clstr_indices] - clstr_cntr, axis=1)
    closest_frmIdx = clstr_indices[np.argmin(dists)]
    key_frmIdx.append(closest_frmIdx)



# Sort key frames to maintain temporal order
key_frmIdx.sort()



# opening the video again to get the selected frames from it to make summarized video
vid = cv2.VideoCapture(input_vid)
frm_ht = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
frm_wt = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))

out = cv2.VideoWriter(output_vid, cv2.VideoWriter_fourcc(*'mp4v'), 30, (frm_wt, frm_ht))




frm_idx = 0
while vid.isOpened():
    ret, frame = vid.read()
    if not ret:
        break
    if frm_idx in key_frmIdx:
        out.write(frame)
    frm_idx += 1

vid.release()
out.release()




# Playing the summarized video whiehc we have saved.
vid_out = cv2.VideoCapture(output_vid)
while vid_out.isOpened():
    ret, frame = vid_out.read()
    if not ret:
        break
    cv2.imshow("Part 1 Output", frame)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break



vid_out.release()
cv2.destroyAllWindows()


