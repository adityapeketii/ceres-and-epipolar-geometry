// extrinsic_estimation_fixed_improved_small_changes.cpp
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <iomanip>
#include <random>
#include <cmath>

// ----------------------------
// Data structures
// ----------------------------
struct Correspondence {
    Eigen::Vector2d pix;   
    Eigen::Vector3d pt3;   
};

// ----------------------------
// Extrinsic Estimator
// ----------------------------
class ExtrinsicEstimator {
private:
    static Eigen::Matrix3d AxisToR(const Eigen::Vector3d& rv) {
        double ang = rv.norm();
        if (ang < 1e-12) return Eigen::Matrix3d::Identity();
        Eigen::AngleAxisd aa(ang, rv / ang);
        return aa.toRotationMatrix();
    }

    static Eigen::Vector3d RToAxis(const Eigen::Matrix3d& R) {
        Eigen::AngleAxisd aa(R);
        if (aa.angle() < 1e-12) return Eigen::Vector3d::Zero();
        return aa.axis() * aa.angle();
    }

    static std::vector<Correspondence> LoadCorr(const std::string& path) {
        std::ifstream f(path);
        std::vector<Correspondence> matches;
        if (!f.is_open()) {
            std::cerr << "Cannot open: " << path << "\n";
            return matches;
        }
        double px, py, X, Y, Z;
        int idx;
        while (f >> px >> py >> X >> Y >> Z >> idx) {
            matches.push_back({Eigen::Vector2d(px, py), Eigen::Vector3d(X, Y, Z)});
        }
        return matches;
    }

    static Eigen::Matrix4d LoadGT(const std::string& path) {
        std::ifstream f(path);
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        if (!f.is_open()) {
            std::cerr << "Cannot open GT file: " << path << "\n";
            return T;
        }
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                f >> T(r, c);
        return T;
    }

    // Ceres functor
    struct ReprojError {
        ReprojError(const Eigen::Vector2d& obs,
                    const Eigen::Vector3d& P,
                    const Eigen::Vector4d& intr)
            : obs_(obs), P_(P), K_(intr) {}

        template <typename T>
        bool operator()(const T* const rotvec,
                        const T* const trans,
                        T* res) const 
        {
            T p[3] = {T(P_[0]), T(P_[1]), T(P_[2])};
            T pc[3];
            ceres::AngleAxisRotatePoint(rotvec, p, pc);

            pc[0] += trans[0];
            pc[1] += trans[1];
            pc[2] += trans[2];

            if (pc[2] == T(0)) pc[2] = T(1e-6);

            T u = T(K_[0]) * (pc[0] / pc[2]) + T(K_[2]);
            T v = T(K_[1]) * (pc[1] / pc[2]) + T(K_[3]);

            res[0] = u - T(obs_[0]);
            res[1] = v - T(obs_[1]);
            return true;
        }

        Eigen::Vector2d obs_;
        Eigen::Vector3d P_;
        Eigen::Vector4d K_;
    };

    static double ComputeRMSE(
        const Eigen::Matrix4d& T,
        const std::vector<Correspondence>& matches,
        const Eigen::Vector4d& K)
    {
        if (matches.empty()) return 0.0;

        Eigen::Matrix3d R = T.block<3,3>(0,0);
        Eigen::Vector3d t = T.block<3,1>(0,3);

        double fx = K[0], fy = K[1], cx = K[2], cy = K[3];

        double err2 = 0.0;
        for (const auto& m : matches) {
            Eigen::Vector3d pc = R * m.pt3 + t;
            if (pc[2] == 0) pc[2] = 1e-6;

            double u = fx * (pc[0] / pc[2]) + cx;
            double v = fy * (pc[1] / pc[2]) + cy;

            Eigen::Vector2d d = Eigen::Vector2d(u, v) - m.pix;
            err2 += d.squaredNorm();
        }

        return std::sqrt(err2 / matches.size());
    }

public:
    static void Solve(
        const std::string& corr_path,
        const std::string& gt_path,
        const Eigen::Vector4d& intr,
        bool use_gt_init = false)
    {
        std::mt19937 rng(std::random_device{}());

        auto matches = LoadCorr(corr_path);
        if (matches.empty()) {
            std::cerr << "No correspondences: " << corr_path << "\n";
            return;
        }

        double mean_z = 0;
        for (auto& m : matches) mean_z += m.pt3.z();
        mean_z /= matches.size();

        Eigen::Matrix4d Tgt = LoadGT(gt_path);
        Eigen::Vector3d t_gt = Tgt.block<3,1>(0,3);
        Eigen::Vector3d rv_gt = RToAxis(Tgt.block<3,3>(0,0));

        double rotvec[3], trans[3];

        if (use_gt_init) {
            std::normal_distribution<double> nR(0.0, 0.02);
            std::normal_distribution<double> nT(0.0, 0.05);
            for (int i = 0; i < 3; i++) rotvec[i] = rv_gt[i] + nR(rng);
            for (int i = 0; i < 3; i++) trans[i] = t_gt[i] + nT(rng);
        } else {
            std::uniform_real_distribution<double> uni_r(-M_PI, M_PI);
            std::uniform_real_distribution<double> uni_xy(-5, 5);

            for (int i = 0; i < 3; i++) rotvec[i] = uni_r(rng);
            trans[0] = uni_xy(rng);
            trans[1] = uni_xy(rng);

            double target = std::max(mean_z * 1.2, 50.0);
            trans[2] = target - mean_z;

            std::normal_distribution<double> jitter(0.0, std::max(1.0, 0.05 * std::abs(trans[2])));
            trans[2] += jitter(rng);
        }

        Eigen::Matrix4d Tinit = Eigen::Matrix4d::Identity();
        Tinit.block<3,3>(0,0) = AxisToR(Eigen::Vector3d(rotvec[0], rotvec[1], rotvec[2]));
        Tinit.block<3,1>(0,3) = Eigen::Map<Eigen::Vector3d>(trans);

        double rmse0 = ComputeRMSE(Tinit, matches, intr);

        std::cout << "\nInit (" << (use_gt_init ? "GT-perturbed" : "Random-safe") << ")\n";
        std::cout << "Initial RMSE: " << rmse0 << "\n";

        ceres::Problem prob;
        for (const auto& m : matches) {
            auto* cost = new ceres::AutoDiffCostFunction<ReprojError, 2, 3, 3>(
                new ReprojError(m.pix, m.pt3, intr));
            prob.AddResidualBlock(cost, nullptr, rotvec, trans);
        }

        ceres::Solver::Options opts;
        opts.linear_solver_type = ceres::DENSE_SCHUR;
        opts.max_num_iterations = 300;
        opts.minimizer_progress_to_stdout = true;

        ceres::Solver::Summary sum;
        ceres::Solve(opts, &prob, &sum);

        Eigen::Matrix4d Test = Eigen::Matrix4d::Identity();
        Test.block<3,3>(0,0) = AxisToR(Eigen::Vector3d(rotvec[0], rotvec[1], rotvec[2]));
        Test.block<3,1>(0,3) = Eigen::Map<Eigen::Vector3d>(trans);

        double rmse_est = ComputeRMSE(Test, matches, intr);
        double rmse_gt  = ComputeRMSE(Tgt, matches, intr);

        std::cout << sum.BriefReport() << "\n";
        std::cout << "Final RMSE: " << rmse_est << " (GT RMSE: " << rmse_gt << ")\n";
    }
};

// ----------------------------
// Main
// ----------------------------
int main() {
    double fx = 800, fy = 800, cx = 320, cy = 240;
    Eigen::Vector4d intr(fx, fy, cx, cy);

    for (int i = 0; i < 5; i++) {
        std::string f_corr = "data/Correspondences/pose_" + std::to_string(i) + ".txt";
        std::string f_gt   = "data/Extrinsics/pose" + std::to_string(i) + ".txt";

        std::cout << "\nFrame " << i << ":\n";

        ExtrinsicEstimator::Solve(f_corr, f_gt, intr, true);
        ExtrinsicEstimator::Solve(f_corr, f_gt, intr, false);
    }

    return 0;
}
