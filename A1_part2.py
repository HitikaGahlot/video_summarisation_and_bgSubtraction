import cv2
import numpy as np 

# class to initialise mean, cariance and weight matrix
class GMMInit:
    def __init__(self, videoObject, output_bg="bg.mp4", output_fg="fg.mp4"):
        ret, frame = videoObject.read()
        if not ret:
            raise ValueError("Cannot read the frame.")

        gray_frm = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
        self.height, self.width = gray_frm.shape
        self.frame_rate = int(videoObject.get(cv2.CAP_PROP_FPS))

        print(f"Frame height = {self.height}, width = {self.width}, FPS = {self.frame_rate}")

        # Initialising mean of one gauusian as grayscale value of first frame and 0 for rest.
        self.mu = np.zeros((self.height, self.width, k), np.float64)
        self.mu[..., -1] = gray_frm  
        
        # initialising sigma of all gaussians.
        self.sigma_sq = np.full((self.height, self.width, k), initial_var, np.float64)

        # initialising weight of one gauusian as 1 and 0 for rest.
        self.wt = np.zeros((self.height, self.width, k), np.float64)
        self.wt[..., -1] = 1.0  
        
        self.bg_model = np.zeros((self.height, self.width), np.uint8)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out_bg = cv2.VideoWriter(output_bg, fourcc, self.frame_rate, (self.width, self.height), isColor=False)
        self.out_fg = cv2.VideoWriter(output_fg, fourcc, self.frame_rate, (self.width, self.height), isColor=False)


#main class for implementing background subtraction through mixture of gaussian models
class GMM_BGS:
    def __init__(self, gmm_init):
        
        self.mu = gmm_init.mu
        self.sigma_sq = gmm_init.sigma_sq
        self.wt = gmm_init.wt
        
        self.bg_model = gmm_init.bg_model
        
        self.out_bg = gmm_init.out_bg
        self.out_fg = gmm_init.out_fg
        
        self.height = gmm_init.height
        self.width = gmm_init.width

    # function to calculate pdf of gauusian function
    def norm_pdf(self, x, mean, std):
        return (1 / (np.sqrt(2 * np.pi) * std)) * np.exp(-0.5 * ((x - mean) / std) ** 2)

    # function to update all gaussian after every frame
    def update_gus(self, gray_frm):
        frame_expanded = np.repeat(gray_frm[:, :, np.newaxis], k, axis=2)
        std = np.sqrt(self.sigma_sq)
        
        #filtering out gaussian matching current pixel
        match_threshold = 2.5 * std
        pixel_diff = np.abs(frame_expanded - self.mu)
        match_mask = pixel_diff <= match_threshold
        rho = alpha * self.norm_pdf(frame_expanded, self.mu, std)
        update_mask = match_mask & (rho > 0)


        # updation for the case if a pixel matches with any one gaussian
        self.mu[update_mask] = (1 - rho[update_mask]) * self.mu[update_mask] + rho[update_mask] * frame_expanded[update_mask]
        diff_sq = (frame_expanded - self.mu) ** 2
        self.sigma_sq[update_mask] = (1 - rho[update_mask]) * self.sigma_sq[update_mask] + rho[update_mask] * diff_sq[update_mask]
        self.wt *= (1 - alpha)
        
        for i in range(k):
            self.wt[..., i][match_mask[..., i]] += alpha
        
        
        unmatched_pixels = ~np.any(match_mask, axis=2)
        
        
        # replacement of least weight gaussian in case of pixel not matching with any existing gaussian
        if np.any(unmatched_pixels):
            # comparing gaussian on basisi of weight/sigma
            omega_by_sigma = self.wt / np.sqrt(self.sigma_sq)
            min_idx = np.argmin(omega_by_sigma, axis=2)
            
            for i in range(k):
                mask = (min_idx == i) & unmatched_pixels
                
                # adding new gaussian with very less weight
                if np.any(mask):
                    self.mu[mask, i] = gray_frm[mask]
                    self.sigma_sq[mask, i] = initial_var
                    self.wt[mask, i] = small_wt
        
        self.wt /= np.sum(self.wt, axis=2, keepdims=True)

    def get_bg(self):
        omega_by_sigma = self.wt / np.sqrt(self.sigma_sq)
        sorted_indices = np.argsort(omega_by_sigma, axis=2)[..., ::-1]
        
        self.mu = np.take_along_axis(self.mu, sorted_indices, axis=2)
        self.sigma_sq = np.take_along_axis(self.sigma_sq, sorted_indices, axis=2)
        self.wt = np.take_along_axis(self.wt, sorted_indices, axis=2)
        
        cumulative_wts = np.cumsum(self.wt, axis=2)
        bg_mask = cumulative_wts < T
        bg_mask[..., 0] = True  
        
        weights = np.where(bg_mask, self.wt, 0)
        normalized_weights = weights / (np.sum(weights, axis=2, keepdims=True) + 1e-10)
        self.bg_model = np.sum(self.mu * normalized_weights, axis=2)

    def run_bgs(self, videoObject):
        while True:
            ret, frame = videoObject.read()
            if not ret:
                break

            gray_frm = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
            self.update_gus(gray_frm)
            self.get_bg()
            
            foreground = cv2.absdiff(gray_frm, self.bg_model)
            _, fg_mask = cv2.threshold(foreground, fg_threshold, 255, cv2.THRESH_BINARY)
            
            fg_image = np.full_like(gray_frm, 5, dtype=np.uint8)
            fg_image[fg_mask > 0] = gray_frm[fg_mask > 0].astype(np.uint8)
            
            self.out_bg.write(self.bg_model.astype(np.uint8))
            self.out_fg.write(fg_image)
            
            cv2.imshow('Original', gray_frm.astype(np.uint8))
            cv2.imshow('Background', self.bg_model.astype(np.uint8))
            cv2.imshow('Foreground', fg_image)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        videoObject.release()
        self.out_bg.release()
        self.out_fg.release()
        cv2.destroyAllWindows()


# Parameters
# number of gaussians in model
k = 3 
# learning rate to update mean, variance and weight
alpha = 0.1
# Threshold to filter out most probable gaussian supporting background
T = 0.7
# threshold for intensity of foreground pixels
fg_threshold = 50
# ninitial variance given to each gaussian
initial_var = 300.0
# nweight given to newly added gaussian
small_wt = 0.01


video_path = "umcp.mpg"

cap = cv2.VideoCapture(video_path)

gmm_init = GMMInit(cap)

bg_subtractor = GMM_BGS(gmm_init)
bg_subtractor.run_bgs(cap)


