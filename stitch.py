import cv2
import numpy as np
import os
import argparse
import csv
import re
from pathlib import Path
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "outputs"
)

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

# Offline test settings. Paths are relative to this file, not the terminal.
TEST_IMAGE_FOLDER = Path(BASE_DIR) / "captures_only" / "20261204_155426_890513"
# Empty = automatically discover ALL capture_###_x..._y..._z....jpg files.
# To select specific files instead, put their names here in a list.
TEST_IMAGE_PATHS = []
# Crop measured in the original 1920 x 1080 camera frames.
OFFLINE_CROP_CENTER = (1037, 704)
OFFLINE_CROP_SIZE = 260
OFFLINE_FRAME_SIZE = (1920, 1080)
# Initial motor-to-image calibration from the uploaded scan; not a physical unit.
OFFLINE_X_PIXELS_PER_UNIT = -114.0 / 106.0
OFFLINE_X_TO_Y_PIXELS_PER_UNIT = -2.0 / 106.0  # slight camera/stage skew
OFFLINE_Y_PIXELS_PER_UNIT = 112.0 / 106.0
OFFLINE_EXPECTED_TOLERANCE = 12.0  # pixels
OFFLINE_NCC_MIN_SCORE = 0.35
OFFLINE_NCC_MIN_PEAK_GAP = 0.06
OFFLINE_SIFT_CONTRAST = 0.015
CAPTURE_PATTERN = re.compile(r"capture_(\d+)_x(-?\d+)_y(-?\d+)_z(-?\d+)\.jpe?g", re.I)

# Where image 2 belongs relative to image 1
# right
# left
# down
# up
# DIRECTION = "right"

MIN_OVERLAP = 0.15 
MAX_OVERLAP = 0.90

LOWE_RATIO = 0.70
MIN_MUTUAL_MATCHES = 8

TRANSLATION_CLUSTER_RADIUS = 8.0
MIN_TRANSLATION_INLIERS = 8
MIN_INLIER_RATIO = 0.25


# live camera state

#these remember the previous camera frame.
previous_frame = None
previous_x = None
previous_y = None

#live mosaic state
captured_frames = []
global_transforms = []

previous_frame = None
previous_transform = None

previous_x = None
previous_y = None

live_pair_number = 0


# camera entry point

def build_mosaic(frames, transforms):

    if len(frames) == 0:
        return None

    all_corners = []

    #find where every image lands
    for frame, H in zip(frames, transforms):

        h, w = frame.shape[:2]

        corners = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ]).reshape(-1, 1, 2)

        transformed_corners = cv2.perspectiveTransform(
            corners,
            H
        )

        all_corners.append(transformed_corners)

    all_corners = np.concatenate(
        all_corners,
        axis=0
    )

    xmin, ymin = np.floor(
        all_corners.min(axis=0).ravel()
    ).astype(int)

    xmax, ymax = np.ceil(
        all_corners.max(axis=0).ravel()
    ).astype(int)

    canvas_width = xmax - xmin
    canvas_height = ymax - ymin

    #shift everything onto positive canvas coordinates
    canvas_shift = np.array([
        [1.0, 0.0, -xmin],
        [0.0, 1.0, -ymin],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    result = np.zeros(
        (canvas_height, canvas_width, 3),
        dtype=np.float32
    )

    result_mask = np.zeros(
        (canvas_height, canvas_width),
        dtype=np.uint8
    )

    #width of the actual feathered seam
    FEATHER_WIDTH = 30

    for i, (frame, H) in enumerate(
        zip(frames, transforms)
    ):

        h, w = frame.shape[:2]

        final_H = canvas_shift @ H

        warped = cv2.warpPerspective(
            frame,
            final_H,
            (canvas_width, canvas_height)
        ).astype(np.float32)

        mask = cv2.warpPerspective(
            np.ones(
                (h, w),
                dtype=np.uint8
            ) * 255,
            final_H,
            (canvas_width, canvas_height),
            flags=cv2.INTER_NEAREST
        )

        new_pixels = mask > 0

        #first image
        if i == 0:

            result[new_pixels] = warped[new_pixels]
            result_mask[new_pixels] = 255

            continue

        old_pixels = result_mask > 0

        #areas only covered by the new image
        only_new = (
            new_pixels
            & ~old_pixels
        )

        result[only_new] = warped[only_new]

        #overlap between mosaic and new image
        overlap = (
            new_pixels
            & old_pixels
        )

        if np.any(overlap):

            ys, xs = np.where(overlap)

            overlap_xmin = xs.min()
            overlap_xmax = xs.max()

            overlap_ymin = ys.min()
            overlap_ymax = ys.max()

            #determine how this image moved relative
            #to the previous image
            previous_H = transforms[i - 1]

            move_x = (
                H[0, 2]
                - previous_H[0, 2]
            )

            move_y = (
                H[1, 2]
                - previous_H[1, 2]
            )

            alpha = np.zeros(
                (canvas_height, canvas_width),
                dtype=np.float32
            )

            #horizontal scan
            if abs(move_x) >= abs(move_y):

                seam = (
                    overlap_xmin
                    + overlap_xmax
                ) / 2.0

                x_coords = np.arange(
                    canvas_width
                )[np.newaxis, :]

                #new image is on the right
                if move_x > 0:

                    alpha_line = (
                        x_coords
                        - (
                            seam
                            - FEATHER_WIDTH / 2
                        )
                    ) / FEATHER_WIDTH

                #new image is on the left
                else:

                    alpha_line = (
                        (
                            seam
                            + FEATHER_WIDTH / 2
                        )
                        - x_coords
                    ) / FEATHER_WIDTH

                alpha_line = np.clip(
                    alpha_line,
                    0.0,
                    1.0
                )

                alpha[:] = alpha_line

            #vertical scan
            else:

                seam = (
                    overlap_ymin
                    + overlap_ymax
                ) / 2.0

                y_coords = np.arange(
                    canvas_height
                )[:, np.newaxis]

                #new image is below
                if move_y > 0:

                    alpha_line = (
                        y_coords
                        - (
                            seam
                            - FEATHER_WIDTH / 2
                        )
                    ) / FEATHER_WIDTH

                #new image is above
                else:

                    alpha_line = (
                        (
                            seam
                            + FEATHER_WIDTH / 2
                        )
                        - y_coords
                    ) / FEATHER_WIDTH

                alpha_line = np.clip(
                    alpha_line,
                    0.0,
                    1.0
                )

                alpha[:] = alpha_line

            #blend only inside the overlap
            a = alpha[overlap][:, np.newaxis]

            result[overlap] = (
                result[overlap] * (1.0 - a)
                + warped[overlap] * a
            )

        result_mask[new_pixels] = 255

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)


def determine_direction(previous_x, previous_y, current_x, current_y):

    dx = current_x - previous_x
    dy = current_y - previous_y

    #no movement
    if dx == 0 and dy == 0:
        raise ValueError("Current image has the same position as the previous image.")

    #horizontal movement
    if abs(dx) > abs(dy):

        if dx > 0:
            return "left"
        else:
            return "right"

    #vertical movement
    else:

        if dy < 0:
            return "up"
        else:
            return "down"


def process_image(frame, x, y, path):
    global previous_frame
    global previous_transform

    global previous_x
    global previous_y

    global captured_frames
    global global_transforms

    global live_pair_number

    print("New camera image received")
    print("Position:", (x, y))
    print("Image path:", path)

    #first image
    if previous_frame is None:

        previous_frame = frame.copy()

        previous_transform = np.eye(
            3,
            dtype=np.float64
        )

        previous_x = x
        previous_y = y

        captured_frames.append(
            frame.copy()
        )

        global_transforms.append(
            previous_transform.copy()
        )

        print("First camera image stored.")
        print("Waiting for next image...")

        return

    print(
        "Stitching previous image",
        (previous_x, previous_y),
        "to current image",
        (x, y)
    )

    direction = determine_direction(
    previous_x,
    previous_y,
    x,
    y
    )

    print(
        "Detected scan direction:",
        direction
    )

    #find the translation between the two neighboring images
    pair_result, pair_H = stitch_pair(
    previous_frame,
    frame,
    direction=direction,
    min_overlap=MIN_OVERLAP,
    max_overlap=MAX_OVERLAP,
    output_folder=OUTPUT_FOLDER
    )

    #pair_H maps the current image into the previous image
    #coordinate system, so combine it with the previous
    #global position
    current_transform = (
        previous_transform
        @ pair_H
    )

    captured_frames.append(frame.copy())

    global_transforms.append(current_transform.copy() )

    #build one mosaic using every image so far
    mosaic = build_mosaic(captured_frames, global_transforms)

    live_pair_number += 1

    output_name = (
        f"live_mosaic_"
        f"{live_pair_number:03d}.jpg"
    )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        output_name
    )

    cv2.imwrite(
        output_path,
        mosaic
    )

    print(
        "Mosaic updated with",
        len(captured_frames),
        "images"
    )

    print(
        "Saved:",
        output_path
    )

    #current image becomes reference for next image
    previous_frame = frame.copy()

    previous_transform = (
        current_transform.copy()
    )

    previous_x = x
    previous_y = y

def make_overlap_masks(
    gray1,
    gray2,
    direction,
    max_overlap
):
    """
    Search only the largest plausible overlap region.
    don't assume the exact overlap percentage.

    ex: if max_overlap = 0.55 and image 2 is to
    the right of image 1:

        image 1 -> search rightmost 55%
        image 2 -> search leftmost 55%
    the actual overlap is determined later.
    """

    h1, w1 = gray1.shape
    h2, w2 = gray2.shape

    mask1 = np.zeros_like(
        gray1,
        dtype=np.uint8
    )

    mask2 = np.zeros_like(
        gray2,
        dtype=np.uint8
    )

    if direction == "right":

        # Right side of image 1
        mask1[
            :,
            int(w1 * (1 - max_overlap)):
        ] = 255

        #left side of image 2
        mask2[
            :,
            :int(w2 * max_overlap)
        ] = 255

    elif direction == "left":

        # Left side of image 1
        mask1[
            :,
            :int(w1 * max_overlap)
        ] = 255

        # right side of image 2
        mask2[
            :,
            int(w2 * (1 - max_overlap)):
        ] = 255

    elif direction == "down":

        # bottom of image 1
        mask1[
            int(h1 * (1 - max_overlap)):,
            :
        ] = 255

        #top of image 2
        mask2[
            :int(h2 * max_overlap),
            :
        ] = 255

    elif direction == "up":

        # top of image 1
        mask1[
            :int(h1 * max_overlap),
            :
        ] = 255

        # bottom of image 2
        mask2[
            int(h2 * (1 - max_overlap)):,
            :
        ] = 255

    else:
        raise ValueError(
            "direction must be right, left, down, or up"
        )

    return mask1, mask2


 
# Lowe ratio test
 

def ratio_test(knn_matches, ratio):
    """
    Applying Lowe's ratio test to SIFT descriptor matches.
    """

    good = []

    for pair in knn_matches:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < ratio * n.distance:
            good.append(m)

    return good


 
# mutual sift matching
 
def find_mutual_sift_matches(
    img1,
    img2,
    direction,
    max_overlap,
    contrast_threshold=0.04
):
    """
    Find sift matches inside the possible overlap area.

    A match is kept only when:

    it passes Lowe's ratio test from image 1 -> image 2.
    it passes Lowe's ratio test from image 2 -> image 1.
    both directions identify the same feature pair.

    mutual matching helps reject ambiguous matches caused by
    repetitive solar panel geometry.
    """

    gray1 = cv2.cvtColor(
        img1,
        cv2.COLOR_BGR2GRAY
    )

    gray2 = cv2.cvtColor(
        img2,
        cv2.COLOR_BGR2GRAY
    )

    mask1, mask2 = make_overlap_masks(
        gray1,
        gray2,
        direction,
        max_overlap
    )

    sift = cv2.SIFT_create(contrastThreshold=contrast_threshold)

    kp1, des1 = sift.detectAndCompute(
        gray1,
        mask1
    )

    kp2, des2 = sift.detectAndCompute(
        gray2,
        mask2
    )

    print(
        "Image 1 overlap keypoints:",
        len(kp1)
    )

    print(
        "Image 2 overlap keypoints:",
        len(kp2)
    )

    if des1 is None or des2 is None:
        raise RuntimeError(
            "Not enough SIFT features found "
            "inside the possible overlap region."
        )

    matcher = cv2.BFMatcher(
        cv2.NORM_L2
    )

    # Image 1 to Image 2
    forward_knn = matcher.knnMatch(
        des1,
        des2,
        k=2
    )

    # Image 2 to Image 1
    reverse_knn = matcher.knnMatch(
        des2,
        des1,
        k=2
    )

    forward = ratio_test(
        forward_knn,
        LOWE_RATIO
    )

    reverse = ratio_test(
        reverse_knn,
        LOWE_RATIO
    )

    # Reverse matches have:
    #
    # queryIdx to image 2
    # trainIdx to image 1
    reverse_pairs = {
        (
            m.trainIdx,
            m.queryIdx
        )
        for m in reverse
    }

    # keep only matches that agree both ways
    mutual = [
        m
        for m in forward
        if (
            m.queryIdx,
            m.trainIdx
        ) in reverse_pairs
    ]

    print(
        "Forward ratio-test matches:",
        len(forward)
    )

    print(
        "Mutual matches:",
        len(mutual)
    )

    if len(mutual) < MIN_MUTUAL_MATCHES:
        raise RuntimeError(
            "Not enough reliable mutual SIFT matches."
        )

    return kp1, kp2, mutual


 
# translation estimation
 

def estimate_translation(
    img1,
    kp1,
    kp2,
    matches,
    direction,
    min_overlap,
    max_overlap,
    expected_shift=None,
    expected_tolerance=12.0
):
    """
    estimate a translation only transformation.

    instead of assuming one exact overlap percentage w:
    
    calculate dx/dy from every feature match
    reject movements outside the allowed overlap range
    reject movement in the wrong direction
    find the largest cluster of similar translations
    use the median of that cluster as the final translation
    calculate the actual overlap from the final translation
    """

    pts1 = np.float32([
        kp1[m.queryIdx].pt
        for m in matches
    ])

    pts2 = np.float32([
        kp2[m.trainIdx].pt
        for m in matches
    ])

    # Translation proposed by each match

    # Transformation required to place image 2
    # into image 1's coordinate system.
    dx = pts1[:, 0] - pts2[:, 0]
    dy = pts1[:, 1] - pts2[:, 1]

    h, w = img1.shape[:2]

    print("\n--- Raw translation information ---")

    print(
        "Median dx from all mutual matches:",
        f"{np.median(dx):.2f}"
    )

    print(
        "Median dy from all mutual matches:",
        f"{np.median(dy):.2f}"
    )


    # convert overlap range into allowed movement range

    if direction in (
        "right",
        "left"
    ):

        # Large overlap = small movement
        min_shift = w * (
            1 - max_overlap
        )

        # Small overlap = large movement
        max_shift = w * (
            1 - min_overlap
        )

        # allow a relatively small amount of unexpected
        # vertical movement
        cross_tolerance = max(
            15.0,
            0.06 * h
        )

        if direction == "right":

            direction_ok = (
                dx > 0
            )

        else:

            direction_ok = (
                dx < 0
            )

        geometry_ok = (
            direction_ok
            & (
                np.abs(dx)
                >= min_shift
            )
            & (
                np.abs(dx)
                <= max_shift
            )
            & (
                np.abs(dy)
                <= cross_tolerance
            )
        )

    else:

        min_shift = h * (
            1 - max_overlap
        )

        max_shift = h * (
            1 - min_overlap
        )

        # allow a relatively small amount of unexpected
        # horizontal movement
        cross_tolerance = max(
            15.0,
            0.06 * w
        )

        if direction == "down":

            direction_ok = (
                dy > 0
            )

        else:

            direction_ok = (
                dy < 0
            )

        geometry_ok = (
            direction_ok
            & (
                np.abs(dy)
                >= min_shift
            )
            & (
                np.abs(dy)
                <= max_shift
            )
            & (
                np.abs(dx)
                <= cross_tolerance
            )
        )


    # Offline only: reject repetitive features with plausible direction but
    # the wrong displacement. Live callers retain the original behavior.
    if expected_shift is not None:
        geometry_ok &= np.hypot(dx - expected_shift[0], dy - expected_shift[1]) <= expected_tolerance

    # keep only geometrically possible matches

    geometry_indices = np.where(
        geometry_ok
    )[0]

    print(
        "Matches consistent with allowed scan motion:",
        len(geometry_indices)
    )

    print(
        "Allowed movement range:",
        f"{min_shift:.1f} to "
        f"{max_shift:.1f} pixels"
    )

    if (
        len(geometry_indices)
        < MIN_TRANSLATION_INLIERS
    ):
        raise RuntimeError(
            "Too few matches agree with the "
            "allowed scan direction/overlap range."
        )


    # find the largest translation cluster

    candidate_dx = dx[
        geometry_indices
    ]

    candidate_dy = dy[
        geometry_indices
    ]

    best_local_indices = None
    best_cluster_size = 0
    best_mean_distance = float("inf")

    for i in range(
        len(geometry_indices)
    ):

        # how far is every candidate translation
        # from candidate i?
        translation_distance = np.sqrt(
            (
                candidate_dx
                - candidate_dx[i]
            ) ** 2
            +
            (
                candidate_dy
                - candidate_dy[i]
            ) ** 2
        )

        cluster_members = np.where(
            translation_distance
            <= TRANSLATION_CLUSTER_RADIUS
        )[0]

        cluster_size = len(
            cluster_members
        )

        if cluster_size == 0:
            continue

        # use descriptor distance as a tie breaker
        original_indices = (
            geometry_indices[
                cluster_members
            ]
        )

        mean_match_distance = np.mean([
            matches[j].distance
            for j in original_indices
        ])

        if (
            cluster_size
            > best_cluster_size
        ):
            best_cluster_size = (
                cluster_size
            )

            best_local_indices = (
                cluster_members
            )

            best_mean_distance = (
                mean_match_distance
            )

        elif (
            cluster_size
            == best_cluster_size
            and mean_match_distance
            < best_mean_distance
        ):
            best_local_indices = (
                cluster_members
            )

            best_mean_distance = (
                mean_match_distance
            )


    if best_local_indices is None:
        raise RuntimeError(
            "Could not find a valid "
            "translation cluster."
        )


    # convert cluster indices back to indices
    # in the full match list
    inlier_indices = geometry_indices[
        best_local_indices
    ]


    # Quality checks

    if (
        len(inlier_indices)
        < MIN_TRANSLATION_INLIERS
    ):
        raise RuntimeError(
            "Not enough matches agree "
            "on one translation."
        )

    inlier_ratio = (
        len(inlier_indices)
        / len(geometry_indices)
    )

    if (
        inlier_ratio
        < MIN_INLIER_RATIO
    ):
        raise RuntimeError(
            "Alignment is unreliable. "
            f"Inlier ratio = "
            f"{inlier_ratio:.2f}"
        )


    # Final translation

    final_dx = float(
        np.median(
            dx[inlier_indices]
        )
    )

    final_dy = float(
        np.median(
            dy[inlier_indices]
        )
    )


    # Calculate actual measured overlap

    if direction in (
        "right",
        "left"
    ):

        measured_overlap = (1 - abs(final_dx) / w)

    else:

        measured_overlap = (
            1
            - abs(final_dy) / h
        )


    print("\n Final alignment")

    print(
        "Estimated translation:"
    )

    print(
        "dx =",
        f"{final_dx:.2f}"
    )

    print(
        "dy =",
        f"{final_dy:.2f}"
    )

    print(
        "Measured overlap:",
        f"{measured_overlap * 100:.1f}%"
    )

    print(
        "Translation inliers:",
        len(inlier_indices)
    )

    print(
        "Inlier ratio:",
        f"{inlier_ratio:.2f}"
    )

    print(
        "-----------------------\n"
    )


    # Translation only transformation matrix

    H = np.array([
        [
            1.0,
            0.0,
            final_dx
        ],
        [
            0.0,
            1.0,
            final_dy
        ],
        [
            0.0,
            0.0,
            1.0
        ]
    ], dtype=np.float64)

    return H, inlier_indices


 
# FEATHER BLENDING
 

def feather_blend(
    img1,
    img2,
    H
):
    """
    Warp image 2 using the estimated translation and
    feather-blend the overlapping region
    """

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners1 = np.float32([
        [0, 0],
        [w1, 0],
        [w1, h1],
        [0, h1]
    ]).reshape(
        -1,
        1,
        2
    )

    corners2 = np.float32([
        [0, 0],
        [w2, 0],
        [w2, h2],
        [0, h2]
    ]).reshape(
        -1,
        1,
        2
    )

    # Find where image 2 lands
    warped_corners2 = (
        cv2.perspectiveTransform(
            corners2,
            H
        )
    )

    # Combine corners from both images
    all_corners = np.concatenate(
        (
            corners1,
            warped_corners2
        ),
        axis=0
    )

    xmin, ymin = np.floor(
        all_corners
        .min(axis=0)
        .ravel()
    ).astype(int)

    xmax, ymax = np.ceil(
        all_corners
        .max(axis=0)
        .ravel()
    ).astype(int)


    # Shift entire mosaic so coordinates are never negative

    translation = np.array([
        [
            1,
            0,
            -xmin
        ],
        [
            0,
            1,
            -ymin
        ],
        [
            0,
            0,
            1
        ]
    ], dtype=np.float64)

    canvas_width = (
        xmax - xmin
    )

    canvas_height = (
        ymax - ymin
    )


    # Warp image 2

    warped2 = cv2.warpPerspective(
        img2,
        translation @ H,
        (
            canvas_width,
            canvas_height
        )
    )


    # Place image 1

    canvas1 = np.zeros_like(
        warped2
    )

    x_offset = -xmin
    y_offset = -ymin

    canvas1[
        y_offset:
        y_offset + h1,

        x_offset:
        x_offset + w1
    ] = img1

    # masks

    mask1 = np.zeros(
        (
            canvas_height,
            canvas_width
        ),
        dtype=np.uint8
    )

    mask1[
        y_offset:
        y_offset + h1,

        x_offset:
        x_offset + w1
    ] = 255


    mask2 = cv2.warpPerspective(
        np.ones(
            (
                h2,
                w2
            ),
            dtype=np.uint8
        ) * 255,

        translation @ H,

        (
            canvas_width,
            canvas_height
        )
    )


    # determine unique and overlapping regions

    only1 = (
        (mask1 > 0)
        & (mask2 == 0)
    )

    only2 = (
        (mask2 > 0)
        & (mask1 == 0)
    )

    overlap = (
        (mask1 > 0)
        & (mask2 > 0)
    )


    result = np.zeros_like(
        warped2
    )

    result[only1] = (
        canvas1[only1]
    )

    result[only2] = (
        warped2[only2]
    )


    # feather blending

    distance1 = (
        cv2.distanceTransform(
            mask1,
            cv2.DIST_L2,
            5
        )
    )

    distance2 = (
        cv2.distanceTransform(
            mask2,
            cv2.DIST_L2,
            5
        )
    )

    weight_sum = (
        distance1
        + distance2
    )

    weight_sum[
        weight_sum == 0
    ] = 1

    weight1 = (
        distance1
        / weight_sum
    )[:, :, np.newaxis]

    weight2 = (
        distance2
        / weight_sum
    )[:, :, np.newaxis]

    blended = (
        canvas1.astype(
            np.float32
        ) * weight1

        +

        warped2.astype(
            np.float32
        ) * weight2
    )

    result[
        overlap
    ] = blended[
        overlap
    ].astype(
        np.uint8
    )

    return result


 
# DEBUG MATCH IMAGES
 

def save_match_debug_images(
    img1,
    img2,
    kp1,
    kp2,
    matches,
    inlier_indices,
    output_folder
):
    """
    Save:

    All mutual matches.
    Only matches used for the final translation.
    """

    all_match_image = cv2.drawMatches(
        img1,
        kp1,
        img2,
        kp2,
        matches,
        None,
        flags=(
            cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
    )

    cv2.imwrite(
        os.path.join(
            output_folder,
            "crop_mutual.jpg"
        ),
        all_match_image
    )


    inlier_matches = [
        matches[i]
        for i in inlier_indices
    ]

    inlier_match_image = (
        cv2.drawMatches(
            img1,
            kp1,
            img2,
            kp2,
            inlier_matches,
            None,
            flags=(
                cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )
        )
    )

    cv2.imwrite(
        os.path.join(
            output_folder,
            "crop_matches_inliers.jpg"
        ),
        inlier_match_image
    )


 
# COMPLETE PAIRWISE STITCH
 

def stitch_pair(
    img1,
    img2,
    direction="right",
    min_overlap=0.15,
    max_overlap=0.55,
    output_folder="outputs"
):
    """
    Complete stitching workflow
    """

    if not (
        0
        < min_overlap
        < max_overlap
        < 1
    ):
        raise ValueError(
            "Overlap range must satisfy: "
            "0 < min_overlap < max_overlap < 1"
        )


    # SIFT matching

    kp1, kp2, matches = (
        find_mutual_sift_matches(
            img1,
            img2,
            direction,
            max_overlap
        )
    )


    # translation estimation

    H, inlier_indices = (
        estimate_translation(
            img1,
            kp1,
            kp2,
            matches,
            direction,
            min_overlap,
            max_overlap
        )
    )


    # save debugging images

    save_match_debug_images(
        img1,
        img2,
        kp1,
        kp2,
        matches,
        inlier_indices,
        output_folder
    )


    # blend

    result = feather_blend(
        img1,
        img2,
        H
    )

    return result, H

def finish_stitching():

    if len(captured_frames) == 0:
        print("No images were captured.")
        return

    final_mosaic = build_mosaic(
        captured_frames,
        global_transforms
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    final_path = os.path.join(
        OUTPUT_FOLDER,
        f"final_mosaic_{timestamp}.jpg"
    )

    saved = cv2.imwrite(
        final_path,
        final_mosaic
    )

    if saved:
        print(
            "Final mosaic saved:",
            os.path.abspath(final_path)
        )
    else:
        print(
            "ERROR: image was not saved"
        )

    print(
        "Images stitched into mosaic:",
        len(captured_frames)
    )

 
# OFFLINE CROPPED SCAN (does not open the camera or connect to the Pico)

def discover_test_images(folder):
    """Read actual positions from filenames; sort by capture number (serpentine)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Scan folder not found: {folder}")
    paths = [folder / p for p in TEST_IMAGE_PATHS] if TEST_IMAGE_PATHS else list(folder.iterdir())
    records = []
    for path in paths:
        match = CAPTURE_PATTERN.fullmatch(path.name)
        if match is None:
            if TEST_IMAGE_PATHS:
                raise ValueError(f"Invalid capture filename: {path.name}")
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        number, x, y, z = map(int, match.groups())
        records.append((number, x, y, z, path))
    records.sort(key=lambda r: r[0])
    if not records:
        raise RuntimeError(f"No matching capture images in {folder}")
    if len({r[0] for r in records}) != len(records):
        raise ValueError("Duplicate capture numbers found.")
    if len({r[3] for r in records}) != 1:
        raise ValueError("Multiple Z heights found; stitch each height separately.")
    if len({(r[1], r[2]) for r in records}) != len(records):
        raise ValueError("Duplicate XY positions found; select one capture per position.")
    return records


def crop_visible_region(frame, center=OFFLINE_CROP_CENTER, size=OFFLINE_CROP_SIZE):
    h, w = frame.shape[:2]
    if (w, h) != OFFLINE_FRAME_SIZE:
        raise ValueError(f"Expected {OFFLINE_FRAME_SIZE} camera resolution, got {(w, h)}. Recalibrate crop.")
    cx, cy = center
    left, top = cx - size // 2, cy - size // 2
    if size <= 0 or left < 0 or top < 0 or left + size > w or top + size > h:
        raise ValueError("Crop is outside image bounds.")
    return frame[top:top + size, left:left + size].copy()


def nominal_shift(p1, p2):
    dx, dy = np.asarray(p2, dtype=float) - p1
    return np.array([dx * OFFLINE_X_PIXELS_PER_UNIT,
                     dy * OFFLINE_Y_PIXELS_PER_UNIT + dx * OFFLINE_X_TO_Y_PIXELS_PER_UNIT])


def offline_neighbors(positions):
    """Adjacent grid neighbors, including across scan rows; no skipped cells."""
    lookup = {p: i for i, p in enumerate(positions)}
    xs = sorted({x for x, y in positions})
    ys = sorted({y for x, y in positions})
    xnext = dict(zip(xs, xs[1:]))
    ynext = dict(zip(ys, ys[1:]))
    for i, (x, y) in enumerate(positions):
        for other in ((xnext.get(x), y), (x, ynext.get(y))):
            j = lookup.get(other)
            if j is not None:
                yield i, j


def highpass_gray(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 2)


def template_shift(a, b, expected):
    """Normalized cross-correlation of a fixed overlap patch, near motor prior."""
    h, w = a.shape
    ex, ey = np.rint(expected).astype(int)
    margin = int(np.ceil(OFFLINE_EXPECTED_TOLERANCE)) + 1
    x0, x1 = max(0, ex)+margin, min(w, w+ex)-margin
    y0, y1 = max(0, ey)+margin, min(h, h+ey)-margin
    if x1-x0 < 24 or y1-y0 < 24:
        raise RuntimeError("Not enough common area for template matching")
    template = a[y0:y1, x0:x1]
    if float(template.std()) < 0.5:
        raise RuntimeError("Overlap patch has too little texture")
    search = b[y0-ey-margin:y1-ey+margin, x0-ex-margin:x1-ex+margin]
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    remaining = np.ones(scores.shape, bool)
    remaining[max(0,y-3):y+4, max(0,x-3):x+4] = False
    gap = peak - float(scores[remaining].max())
    return np.array([ex+margin-x, ey+margin-y], float), peak, gap


def verify_template_shift(a, b, expected):
    forward, score1, gap1 = template_shift(a, b, expected)
    reverse, score2, gap2 = template_shift(b, a, -expected)
    score, gap = min(score1, score2), min(gap1, gap2)
    shift = (forward-reverse)/2
    if (score < OFFLINE_NCC_MIN_SCORE or gap < OFFLINE_NCC_MIN_PEAK_GAP
            or np.linalg.norm(forward+reverse) > 2
            or np.linalg.norm(shift-expected) > OFFLINE_EXPECTED_TOLERANCE):
        raise RuntimeError(f"Ambiguous template match (score={score:.3f}, peak gap={gap:.3f})")
    return shift, score, gap


def solve_offline_transforms(positions, accepted_edges):
    """Global least squares: accepted image edges refine a motor-coordinate grid prior.

    No chaining across an entire serpentine scan: prevents accumulated drift.
    Every image stays in the mosaic, even if its features cannot be matched.
    """
    n = len(positions)
    nominal = np.array([nominal_shift(positions[0], p) for p in positions])
    A = [row for row in np.eye(n)]
    B = [row for row in nominal]
    # SIFT edges get greater weight than template edges; both refine the prior.
    for i, j, shift, weight in accepted_edges:
        row = np.zeros(n)
        row[i], row[j] = -weight, weight
        A.append(row)
        B.append(weight * shift)
    xy = np.linalg.lstsq(np.asarray(A), np.asarray(B), rcond=None)[0]
    xy -= xy[0].copy()
    transforms = []
    for x, y in xy:
        H = np.eye(3, dtype=np.float64)
        H[0, 2], H[1, 2] = x, y
        transforms.append(H)
    return transforms


def build_offline_mosaic(frames, transforms):
    """Feather every tile on all four edges, independent of serpentine order.

    Uses the original translation model; local warps avoid allocating a full
    canvas per frame. Black pixels in a solar cell are valid image content.
    """
    boxes = [(H[0, 2], H[1, 2], f.shape[1], f.shape[0]) for f, H in zip(frames, transforms)]
    xmin = int(np.floor(min(x for x, y, w, h in boxes)))
    ymin = int(np.floor(min(y for x, y, w, h in boxes)))
    xmax = int(np.ceil(max(x + w for x, y, w, h in boxes)))
    ymax = int(np.ceil(max(y + h for x, y, w, h in boxes)))
    total = np.zeros((ymax-ymin, xmax-xmin, 3), np.float32)
    weights = np.zeros(total.shape[:2], np.float32)
    for frame, (x, y, w, h) in zip(frames, boxes):
        xx, yy = x-xmin, y-ymin
        ix, iy = int(np.floor(xx)), int(np.floor(yy))
        ww, hh = min(w+1, total.shape[1]-ix), min(h+1, total.shape[0]-iy)
        dx = np.minimum(np.arange(w)+1, w-np.arange(w))
        dy = np.minimum(np.arange(h)+1, h-np.arange(h))
        weight = np.minimum(np.minimum(dy[:, None], dx[None, :]), 30).astype(np.float32) / 30
        H = np.array([[1., 0., xx-ix], [0., 1., yy-iy]])
        local_weight = cv2.warpAffine(weight, H, (ww, hh))
        local = cv2.warpAffine(frame.astype(np.float32)*weight[..., None], H, (ww, hh))
        total[iy:iy+hh, ix:ix+ww] += local
        weights[iy:iy+hh, ix:ix+ww] += local_weight
    return np.clip(total / np.maximum(weights[..., None], 1e-8), 0, 255).astype(np.uint8)


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")


def run_offline(folder=TEST_IMAGE_FOLDER, output=None, strict=False):
    records = discover_test_images(folder)
    out = Path(output) if output else Path(OUTPUT_FOLDER) / ("offline_" + Path(folder).name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=True)
    debug = out / "matches"
    debug.mkdir(exist_ok=True)
    frames, positions = [], []
    for number, x, y, z, path in records:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Could not load {path}")
        frames.append(crop_visible_region(image))
        positions.append((x, y))
    write_image(out / "crop_preview.png", frames[0])
    print(f"Loaded {len(frames)} images; crop {OFFLINE_CROP_SIZE} x {OFFLINE_CROP_SIZE}")
    xs, ys = {x for x, y in positions}, {y for x, y in positions}
    missing = sorted({(x, y) for x in xs for y in ys} - set(positions))
    if missing:
        print(f"WARNING: {len(missing)} missing positions in observed rectangular grid: {missing}")
    accepted, logs = [], []
    highpass = [highpass_gray(frame) for frame in frames]
    for i, j in offline_neighbors(positions):
        p1, p2 = positions[i], positions[j]
        direction = determine_direction(*p1, *p2)
        expected = nominal_shift(p1, p2)
        label = f"{records[i][0]:03d}_{records[j][0]:03d}"
        print(f"\nPair {label}: {direction}; expected {expected.round(2)}")
        reason = ""
        measured = None
        ncc_score, ncc_gap = "", ""
        try:
            kp1, kp2, matches = find_mutual_sift_matches(frames[i], frames[j], direction, MAX_OVERLAP, OFFLINE_SIFT_CONTRAST)
            H, inliers = estimate_translation(frames[i], kp1, kp2, matches, direction, MIN_OVERLAP, MAX_OVERLAP,
                                             expected, OFFLINE_EXPECTED_TOLERANCE)
            measured = H[:2, 2].copy()
            accepted.append((i, j, measured, 2.0))
            match_dir = debug / label
            match_dir.mkdir(exist_ok=True)
            save_match_debug_images(frames[i], frames[j], kp1, kp2, matches, inliers, str(match_dir))
            status = "SIFT"
            print("Accepted SIFT translation")
        except RuntimeError as exc:
            reason = str(exc)
            try:
                measured, ncc_score, ncc_gap = verify_template_shift(highpass[i], highpass[j], expected)
                accepted.append((i, j, measured, 1.5))
                status = "TEMPLATE_NCC"
                print(f"SIFT rejected; accepted template translation {measured}, score={ncc_score:.3f}")
            except RuntimeError as ncc_exc:
                reason += f"; {ncc_exc}"
                status = "MOTOR_PRIOR_ONLY"
                print(f"WARNING: {reason} Using coordinate prior for this pair (not a measured alignment).")
        logs.append([records[i][0], records[j][0], direction, status, *expected,
                     *(measured if measured is not None else ("", "")), ncc_score, ncc_gap, reason])
    with (out / "alignment_report.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["capture_a", "capture_b", "direction", "method", "expected_dx", "expected_dy", "measured_dx", "measured_dy", "ncc_score", "ncc_peak_gap", "reason"])
        writer.writerows(logs)
    if strict and (len(accepted) != len(logs) or not logs or missing):
        raise RuntimeError(f"Strict mode: not all neighboring pairs were verified or grid incomplete. See {out / 'alignment_report.csv'}")
    transforms = solve_offline_transforms(positions, accepted)
    with (out / "image_placements.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["capture", "x", "y", "z", "mosaic_dx", "mosaic_dy", "has_accepted_image_edge"])
        supported = {i for a, b, _, _ in accepted for i in (a, b)}
        for i, (record, H) in enumerate(zip(records, transforms)):
            writer.writerow([*record[:4], H[0, 2], H[1, 2], i in supported])
    mosaic = build_offline_mosaic(frames, transforms)
    write_image(out / "final_mosaic.png", mosaic)
    counts = {method: sum(row[3] == method for row in logs) for method in ("SIFT", "TEMPLATE_NCC", "MOTOR_PRIOR_ONLY")}
    print(f"\nImages included: {len(frames)}; adjacent pairs: {len(logs)}; methods: {counts}")
    print(f"Mosaic saved: {out / 'final_mosaic.png'}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stitch saved cropped solar-cell captures without camera or motor.")
    parser.add_argument("--folder", type=Path, default=TEST_IMAGE_FOLDER, help="Folder containing original capture JPGs")
    parser.add_argument("--output", type=Path, default=None, help="Optional output folder")
    parser.add_argument("--strict", action="store_true", help="Reject a mosaic if any adjacent pair lacks accepted image registration or observed grid is incomplete")
    args = parser.parse_args()
    run_offline(args.folder, args.output, args.strict)
