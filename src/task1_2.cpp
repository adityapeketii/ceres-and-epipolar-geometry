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
#include <numeric>

struct Correspondence {
    Eigen::Vector2d pixel;
    Eigen::Vector3d point;
};

struct OptimizationResult {
    double initial_rmse;
    double final_rmse;
    double final_cost;
    int num_iterations;
    bool converged;
    Eigen::Matrix4d T_estimated;
    Eigen::Matrix4d T_ground_truth;
    double rotation_error_deg;
    double translation_error;
    std::vector<double> cost_history;
    std::vector<double> residuals;
    std::vector<double> weight_values;
};

class CostLogger : public ceres::IterationCallback {
public:
    explicit CostLogger(std::vector<double>* log_ptr)
        : costs(log_ptr) {}

    ceres::CallbackReturnType operator()(const ceres::IterationSummary& s) override {
        costs->push_back(s.cost);
        return ceres::SOLVER_CONTINUE;
    }

private:
    std::vector<double>* costs;
};

class ExtrinsicEstimator {
public:
    static Eigen::Matrix3d AxisAngleToRotMat(const Eigen::Vector3d& rv) {
        double ang = rv.norm();
        if (ang < 1e-12) return Eigen::Matrix3d::Identity();
        Eigen::AngleAxisd aa(ang, rv / ang);
        return aa.toRotationMatrix();
    }

    static Eigen::Vector3d RotMatToAxisAngle(const Eigen::Matrix3d& R) {
        Eigen::AngleAxisd aa(R);
        if (aa.angle() < 1e-12) return Eigen::Vector3d::Zero();
        return aa.axis() * aa.angle();
    }

    static std::vector<Correspondence> LoadCorr(const std::string& path) {
        std::ifstream f(path);
        std::vector<Correspondence> matches;
        if (!f) {
            std::cerr << "Could not read: " << path << "\n";
            return matches;
        }
        double u, v, X, Y, Z;
        int idx;
        while (f >> u >> v >> X >> Y >> Z >> idx) {
            matches.push_back({Eigen::Vector2d(u, v), Eigen::Vector3d(X, Y, Z)});
        }
        return matches;
    }

    static Eigen::Matrix4d LoadGT(const std::string& path) {
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        std::ifstream f(path);
        if (!f) {
            std::cerr << "GT missing: " << path << "\n";
            return T;
        }
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                f >> T(r, c);
        return T;
    }

    // very small change: name "outlier_rate" instead of "outlier_fraction"
    static std::vector<Correspondence> InjectOutliers(
        const std::vector<Correspondence>& in_corr,
        double outlier_rate,
        std::mt19937& rng)
    {
        if (outlier_rate <= 1e-6) return in_corr;

        size_t N = in_corr.size();
        if (N < 2) return in_corr;

        std::vector<Eigen::Vector3d> pts;
        pts.reserve(N);
        for (const auto& m : in_corr) pts.push_back(m.point);

        std::vector<Correspondence> modified = in_corr;

        size_t K = std::round(N * outlier_rate);

        std::vector<size_t> ids(N);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);

        std::uniform_int_distribution<size_t> pick(0, N - 1);

        for (size_t i = 0; i < K; i++) {
            size_t bad = ids[i];
            size_t new_id = bad;
            while (new_id == bad) new_id = pick(rng);
            modified[bad].point = pts[new_id];
        }

        return modified;
    }

    struct ReprojError {
        ReprojError(const Eigen::Vector2d& obs,
                    const Eigen::Vector3d& P,
                    const Eigen::Vector4d& intr)
            : obs_(obs), P_(P), intr_(intr) {}

        template <typename T>
        bool operator()(const T* const rotvec, const T* const trans, T* res) const {
            T p[3] = {T(P_[0]), T(P_[1]), T(P_[2])};
            T p2[3];
            ceres::AngleAxisRotatePoint(rotvec, p, p2);
            p2[0] += trans[0];
            p2[1] += trans[1];
            p2[2] += trans[2];

            T z = (p2[2] == T(0) ? T(1e-6) : p2[2]);

            T fx = T(intr_[0]);
            T fy = T(intr_[1]);
            T cx = T(intr_[2]);
            T cy = T(intr_[3]);

            T x = p2[0] / z;
            T y = p2[1] / z;

            res[0] = fx * x + cx - T(obs_[0]);
            res[1] = fy * y + cy - T(obs_[1]);
            return true;
        }

        Eigen::Vector2d obs_;
        Eigen::Vector3d P_;
        Eigen::Vector4d intr_;
    };

    static double ComputeRMSE(const Eigen::Matrix4d& T,
                              const std::vector<Correspondence>& matches,
                              const Eigen::Vector4d& intr)
    {
        if (matches.empty()) return 0.0;

        Eigen::Matrix3d R = T.block<3,3>(0,0);
        Eigen::Vector3d t = T.block<3,1>(0,3);

        double fx = intr[0], fy = intr[1], cx = intr[2], cy = intr[3];

        double e2 = 0;
        for (const auto& m : matches) {
            Eigen::Vector3d p = R * m.point + t;
            if (p[2] == 0) p[2] = 1e-6;

            double u = fx * (p[0] / p[2]) + cx;
            double v = fy * (p[1] / p[2]) + cy;

            Eigen::Vector2d diff(u - m.pixel[0], v - m.pixel[1]);
            e2 += diff.squaredNorm();
        }

        return std::sqrt(e2 / matches.size());
    }

    static double RotErr(const Eigen::Matrix3d& Re, const Eigen::Matrix3d& Rg) {
        Eigen::Matrix3d Rerr = Rg.transpose() * Re;
        return Eigen::AngleAxisd(Rerr).angle() * 180.0 / M_PI;
    }

    static double TransErr(const Eigen::Vector3d& te, const Eigen::Vector3d& tg) {
        return (te - tg).norm();
    }

    static OptimizationResult Solve(const std::vector<Correspondence>& matches,
                                    const std::string& gt_path,
                                    const Eigen::Vector4d& intr,
                                    const std::string& loss_type = "L2",
                                    bool init_from_gt = false)
    {
        OptimizationResult out;

        std::random_device rd;
        std::mt19937 rng(rd());

        double mean_z = 0;
        for (const auto& m : matches) mean_z += m.point.z();
        mean_z /= matches.size();

        Eigen::Matrix4d Tgt = LoadGT(gt_path);
        out.T_ground_truth = Tgt;

        Eigen::Vector3d t_gt = Tgt.block<3,1>(0,3);
        Eigen::Vector3d rv_gt = RotMatToAxisAngle(Tgt.block<3,3>(0,0));

        double rot_vec[3];
        double trans_vec[3];

        if (init_from_gt) {
            std::normal_distribution<double> noise_r(0.0, 0.02);
            std::normal_distribution<double> noise_t(0.0, 0.05);
            for (int i = 0; i < 3; i++) rot_vec[i] = rv_gt[i] + noise_r(rng);
            for (int i = 0; i < 3; i++) trans_vec[i] = t_gt[i] + noise_t(rng);
        } else {
            std::uniform_real_distribution<double> unif_r(-M_PI, M_PI);
            std::uniform_real_distribution<double> unif_xy(-5.0, 5.0);

            for (int i = 0; i < 3; i++) rot_vec[i] = unif_r(rng);
            trans_vec[0] = unif_xy(rng);
            trans_vec[1] = unif_xy(rng);

            double d = std::max(mean_z * 1.2, 50.0);
            trans_vec[2] = d - mean_z;

            std::normal_distribution<double> jitter(0.0, std::max(1.0, 0.05 * std::abs(trans_vec[2])));
            trans_vec[2] += jitter(rng);
        }

        // compute initial RMSE
        Eigen::Matrix4d Tinit = Eigen::Matrix4d::Identity();
        Tinit.block<3,3>(0,0) = AxisAngleToRotMat(Eigen::Vector3d(rot_vec[0], rot_vec[1], rot_vec[2]));
        Tinit.block<3,1>(0,3) = Eigen::Map<Eigen::Vector3d>(trans_vec);
        out.initial_rmse = ComputeRMSE(Tinit, matches, intr);

        ceres::LossFunction* loss = nullptr;
        if (loss_type == "Huber") loss = new ceres::HuberLoss(1.0);
        else if (loss_type == "Cauchy") loss = new ceres::CauchyLoss(1.0);

        ceres::Problem prob;
        for (const auto& m : matches) {
            ceres::CostFunction* cfun =
                new ceres::AutoDiffCostFunction<ReprojError, 2, 3, 3>(
                    new ReprojError(m.pixel, m.point, intr));
            prob.AddResidualBlock(cfun, loss, rot_vec, trans_vec);
        }

        ceres::Solver::Options opts;
        opts.linear_solver_type = ceres::DENSE_SCHUR;
        opts.max_num_iterations = 100;
        opts.num_threads = 4;

        CostLogger cb(&out.cost_history);
        opts.callbacks.push_back(&cb);
        opts.update_state_every_iteration = true;

        ceres::Solver::Summary sum;
        ceres::Solve(opts, &prob, &sum);

        out.num_iterations = sum.num_successful_steps + sum.num_unsuccessful_steps;
        out.converged = (sum.termination_type == ceres::CONVERGENCE);
        out.final_cost = sum.final_cost;

        Eigen::Vector3d rv_final(rot_vec[0], rot_vec[1], rot_vec[2]);
        out.T_estimated = Eigen::Matrix4d::Identity();
        out.T_estimated.block<3,3>(0,0) = AxisAngleToRotMat(rv_final);
        out.T_estimated.block<3,1>(0,3) = Eigen::Map<Eigen::Vector3d>(trans_vec);

        out.final_rmse = ComputeRMSE(out.T_estimated, matches, intr);

        out.rotation_error_deg =
            RotErr(out.T_estimated.block<3,3>(0,0), Tgt.block<3,3>(0,0));

        out.translation_error =
            TransErr(out.T_estimated.block<3,1>(0,3), Tgt.block<3,1>(0,3));

        return out;
    }
};

int main() {
    double fx = 800, fy = 800, cx = 320, cy = 240;
    Eigen::Vector4d K(fx, fy, cx, cy);

    std::mt19937 rng(std::random_device{}());

    std::vector<double> outlier_levels = {0.0, 0.1, 0.2, 0.3};
    std::vector<std::string> losses = {"L2", "Huber", "Cauchy"};

    int idx = 0;

    std::string corr_file = "data/Correspondences/pose_" + std::to_string(idx) + ".txt";
    std::string gt_file   = "data/Extrinsics/pose" + std::to_string(idx) + ".txt";

    auto corr = ExtrinsicEstimator::LoadCorr(corr_file);
    if (corr.empty()) {
        std::cerr << "No data\n";
        return -1;
    }

    std::ofstream log_file("results/summary.csv");
    log_file << "Loss,Outlier,InitRMSE,FinalRMSE,Iter,Conv,FinalCost,RotErr,TransErr\n";

    for (const auto& L : losses) {
        for (double f : outlier_levels) {
            auto noisy = ExtrinsicEstimator::InjectOutliers(corr, f, rng);

            auto res = ExtrinsicEstimator::Solve(noisy, gt_file, K, L, true);

            log_file << L << "," << f << ","
                     << res.initial_rmse << "," << res.final_rmse << ","
                     << res.num_iterations << "," << (res.converged ? 1 : 0) << ","
                     << res.final_cost << "," << res.rotation_error_deg << ","
                     << res.translation_error << "\n";
        }
    }

    return 0;
}
