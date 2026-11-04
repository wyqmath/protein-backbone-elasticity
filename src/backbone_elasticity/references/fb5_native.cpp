// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2006-2008 Wouter Boomsma, Thomas Hamelryck.
// Adapted from BackboneDBN 0.24: https://sourceforge.net/projects/phaistos/files/BackboneDBN/0.24/
// Modified bridge: stable normalization/sampling and corrected backbone geometry.
// Retains original LGPL-3.0-or-later licensing; see third_party/COPYING{,.LESSER}.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "backboneDBN_fb5.h"

namespace {
const int K = 75;
const std::string alphabet = "ACDEFGHIKLMNPQRSTVWY";
const double pi = 3.141592653589793238462643383279502884;

class StableFB5 : public BackboneDBN_FB5 {
public:
    StableFB5(int length, const std::string &parameters, RandomNumberEngine *rng)
        : BackboneDBN_FB5(length, parameters, NORMAL, NORMAL, rng) {}

    void sample_conditioned_hidden(int length) {
        double log_weights[K], probabilities[K];
        int next = -1;
        for (int position=length-1; position>=0; --position) {
            double largest = -std::numeric_limits<double>::infinity();
            for (int state=0; state<K; ++state) {
                log_weights[state] = fw[position][state];
                if (next>=0) log_weights[state] += hiddenNode->transition_log(state,next);
                if (std::isnan(log_weights[state]) || log_weights[state]==std::numeric_limits<double>::infinity())
                    throw std::runtime_error("Invalid hidden conditional log weight");
                largest = std::max(largest,log_weights[state]);
            }
            if (!std::isfinite(largest)) throw std::runtime_error("Hidden conditional has zero probability");
            for (int state=0; state<K; ++state) probabilities[state]=std::exp(log_weights[state]-largest);
            double normalization=0.;
            next=DiscreteSampler::sample(K,probabilities,&normalization,random_number_engine);
            if (!std::isfinite(normalization) || normalization<=0. || next<0 || next>=K || probabilities[next]<=0.)
                throw std::runtime_error("Invalid normalized hidden-state sample");
            hiddenNode->seq[position]=next;
        }
    }
};


void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

std::uint64_t integer(const std::string &text, std::uint64_t limit) {
    require(!text.empty() && text.find_first_not_of("0123456789") == std::string::npos,
            "Expected unsigned decimal integer");
    errno = 0;
    char *end = NULL;
    unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    require(errno != ERANGE && *end == '\0' && value <= limit, "Integer outside range");
    return value;
}

std::string quote(const std::string &s) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        else out << c;
    }
    out << '"';
    return out.str();
}

void fresh(const std::string &path) {
    std::ifstream file(path.c_str(), std::ios::binary);
    require(!file.good(), "Refusing to overwrite " + path);
}

template <typename T> void finite_vector(const std::vector<T> &v, unsigned size) {
    require(v.size() == size, "Incorrect parameter vector dimensions");
    for (unsigned i = 0; i < v.size(); ++i)
        require(std::isfinite(v[i]), "Nonfinite parameter");
}

void probability_vector(const std::vector<double> &v, bool exact) {
    double sum = 0.;
    for (double value : v) {
        require(value >= 0 && std::isfinite(value), "Invalid categorical probability");
        sum += value;
    }
    require(sum > 0, "Zero categorical row");
    if (exact) require(std::abs(sum-1.) < 2e-10,
        "Production requires normalized export_upstream parameters, not raw rounded vendor tables");
}

struct Params {
    std::vector<double> k, b, initial;
    std::vector<std::vector<double> > transition, aa, ss, e[3];
    explicit Params(const std::string &path, bool exact) {
        std::ifstream file(path.c_str());
        require(file.good(), "Cannot read parameter file");
        Parameters p(path);
        k = p.getNodeParameters<std::vector<double> >("FB5", "FB5", "KAPPA");
        b = p.getNodeParameters<std::vector<double> >("FB5", "FB5", "BETA");
        initial = p.getNodeParameters<std::vector<double> >("DISCRETE", "HIDDEN", "START");
        transition = p.getNodeParameters<std::vector<std::vector<double> > >("DISCRETE", "HIDDEN", "TRANSITION");
        aa = p.getNodeParameters<std::vector<std::vector<double> > >("DISCRETE", "AA", "EMISSION");
        ss = p.getNodeParameters<std::vector<std::vector<double> > >("DISCRETE", "SS", "EMISSION");
        e[0] = p.getNodeParameters<std::vector<std::vector<double> > >("FB5", "FB5", "E1");
        e[1] = p.getNodeParameters<std::vector<std::vector<double> > >("FB5", "FB5", "E2");
        e[2] = p.getNodeParameters<std::vector<std::vector<double> > >("FB5", "FB5", "E3");
        finite_vector(k, K); finite_vector(b, K); finite_vector(initial, K);
        require(transition.size() == K && aa.size() == K && ss.size() == K,
                "Expected 75 categorical rows");
        probability_vector(initial, exact);
        for (int a = 0; a < 3; ++a) require(e[a].size() == K, "Expected 75 Kent frames");
        for (int h = 0; h < K; ++h) {
            require(k[h] > 2*b[h] && b[h] >= 0, "Kent constraint k>2b>=0 violated");
            finite_vector(transition[h], K); finite_vector(aa[h], 20); finite_vector(ss[h], 3);
            probability_vector(transition[h], exact); probability_vector(aa[h], exact); probability_vector(ss[h], exact);
            for (int a = 0; a < 3; ++a) finite_vector(e[a][h], 3);
            if (exact) {
                for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) {
                    double dot = 0.;
                    for (int d = 0; d < 3; ++d) dot += e[a][h][d]*e[c][h][d];
                    require(std::abs(dot-(a == c ? 1. : 0.)) < 2e-9,
                            "Production requires corrected orthonormal frames from export_upstream");
                }
            }
        }
    }
};

class AuthorFull {
    double a, b, gamma, c2, lam1, lam2;
    double frame[3][3];
    boost::variate_generator<RandomNumberEngine&, boost::uniform_real<> > uniform;
public:
    std::uint64_t attempts;
    AuthorFull(double kappa, double beta, const Params &p, int h, RandomNumberEngine &rng)
        : uniform(rng, boost::uniform_real<>(0, 1)), attempts(0) {
        a = 4*(kappa-2*beta); b = 4*(kappa+2*beta); gamma = (b-a)/2;
        c2 = .5*b/(b-gamma);
        lam1 = std::sqrt(a+2*std::sqrt(gamma)); lam2 = std::sqrt(b);
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) frame[i][j] = p.e[i][h][j];
    }
    void sample(double *angles) {
        for (std::uint64_t trial = 0; trial < 100000000ULL; ++trial) {
            ++attempts;
            double v1 = uniform(), v2 = uniform(), u1 = uniform(), u2 = uniform();
            double x1 = -std::log1p(v1*std::expm1(-lam1))/lam1;
            double x2 = -std::log1p(v2*std::expm1(-lam2))/lam2;
            double r2 = x1*x1+x2*x2;
            if (r2 > 1) continue;
            double lr1 = -.5*(a*x1*x1+gamma*x1*x1*x1*x1)-1+lam1*x1;
            double lr2 = -.5*(b*x2*x2-gamma*x2*x2*x2*x2)-c2+lam2*x2;
            require(lr1 < 1e-8 && lr2 < 1e-8, "Author rejection envelope violated");
            if (std::log(u1) > lr1 || std::log(u2) > lr2) continue;
            if (uniform() < .5) x1 = -x1;
            if (uniform() < .5) x2 = -x2;
            double point[3] = {1-2*r2, 2*x1*std::sqrt(std::max(0., 1-r2)),
                                            2*x2*std::sqrt(std::max(0., 1-r2))};
            double rotated[3] = {0., 0., 0.};
            for (int j = 0; j < 3; ++j) for (int i = 0; i < 3; ++i) rotated[j] += frame[i][j]*point[i];
            angles[0] = std::acos(std::max(-1., std::min(1., rotated[0])));
            angles[1] = std::atan2(rotated[2], rotated[1]);
            return;
        }
        throw std::runtime_error("Kent rejection exceeded 1e8 proposals; no approximate fallback");
    }
};

class Npy {
    std::ofstream stream;
public:
    Npy(const std::string &path, const std::string &dtype, const std::vector<std::uint64_t> &shape) {
        fresh(path);
        stream.open(path.c_str(), std::ios::binary);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        std::ostringstream tuple;
        tuple << '(';
        for (std::uint64_t size : shape) tuple << size << ", ";
        tuple << ')';
        std::string header = "{'descr': '"+dtype+"', 'fortran_order': False, 'shape': "+tuple.str()+", }";
        std::size_t padding = (64-(10+header.size()+1)%64)%64;
        header += std::string(padding, ' ')+"\n";
        require(header.size() < 65536, "NPY header too large");
        const char magic[] = {'\x93','N','U','M','P','Y',1,0};
        stream.write(magic, 8);
        char length[2] = {char(header.size()%256), char(header.size()/256)};
        stream.write(length, 2); stream.write(header.data(), header.size());
    }
    template <typename T> void write(const std::vector<T> &values) {
        stream.write(reinterpret_cast<const char*>(values.data()), sizeof(T)*values.size());
    }
    void close() { stream.flush(); stream.close(); }
};

typedef std::vector<double> Vec;
Vec subtract(const Vec &a, const Vec &b) { Vec x(3); for (int j=0;j<3;++j) x[j]=a[j]-b[j]; return x; }
Vec cross(const Vec &a, const Vec &b) {
    return Vec{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
void normalize(Vec &v) {
    double norm = std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    require(norm > 1e-14 && std::isfinite(norm), "Degenerate CA frame");
    for (double &value : v) value /= norm;
}

std::vector<double> ca_coordinates(const std::vector<double> &angles, int length) {
    const double distance = 3.8;
    std::vector<Vec> xyz(length, Vec(3, 0.));
    if (length > 1) xyz[1][0] = distance;
    if (length > 2) {
        xyz[2][0] = distance*(1-std::cos(angles[2]));
        xyz[2][1] = distance*std::sin(angles[2]);
    }
    for (int i = 3; i < length; ++i) {
        double theta = angles[2*(i-1)], tau = angles[2*(i-1)+1];
        Vec tangent = subtract(xyz[i-1], xyz[i-2]); normalize(tangent);
        Vec normal = cross(subtract(xyz[i-2], xyz[i-3]), tangent); normalize(normal);
        Vec inplane = cross(normal, tangent);
        for (int j=0;j<3;++j) {
            xyz[i][j] = xyz[i-1][j]+distance*(-std::cos(theta)*tangent[j]+std::sin(theta)*(
                                         std::cos(tau)*inplane[j]+std::sin(tau)*normal[j]));
            require(std::isfinite(xyz[i][j]), "Nonfinite CA coordinate");
        }
    }
    std::vector<double> packed;
    packed.reserve(length*3);
    for (const Vec &v : xyz) packed.insert(packed.end(), v.begin(), v.end());
    return packed;
}

void audit(BackboneDBN_FB5 &model, const std::string &input, const std::string &output) {
    const int length = model.size();
    std::ifstream in(input.c_str());
    require(in.good(), "Cannot open audit angle input");
    model.angleNode->fixed = true;
    for (int i=0;i<length;++i) {
        double theta, tau; int a, b;
        require(bool(in >> theta >> tau >> a >> b), "Invalid audit input (expected L rows theta tau m0 m1)");
        require((a==0 || a==1) && a==b, "Original native audit supports complete/both-missing observations only");
        require(std::isfinite(theta) && std::isfinite(tau), "Audit input must use finite placeholders for missing angles");
        model.angleNode->seq[i][0] = theta; model.angleNode->seq[i][1] = tau;
        model.angleNode->seq_observed[i] = a == 1;
    }
    std::string extra;
    require(!(in >> extra), "Extra data in audit input");
    double ll = model.forward_log(0, length);
    require(std::isfinite(ll), "Nonfinite original likelihood");
    std::vector<std::vector<double> > posterior = model.posterior();
    fresh(output);
    std::ofstream out(output.c_str()); out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << "{\"complete\":true,\"normalization\":\"upstream_asymptotic\",\"log_likelihood\":" << ll;
    out << ",\"log_angular_emissions\":[";
    for (int i=0;i<length;++i) {
        if (i) out << ',';
        out << '[';
        for (int h=0;h<K;++h) {
            if (h) out << ',';
            out << (model.angleNode->seq_observed[i] ? model.angleNode->emission_log(h, model.angleNode->seq[i]) : 0.);
        }
        out << ']';
    }
    out << "],\"posterior\":[";
    for (int i=0;i<length;++i) {
        if (i) out << ',';
        out << '[';
        for (int h=0;h<K;++h) { if (h) out << ','; out << posterior[i][h]; }
        out << ']';
    }
    out << "]}\n"; out.flush(); out.close();
}

int run(int argc, char **argv) {
    std::string parameters, sequence, output, mode="sample", sampler="author_full", angles_input;
    std::uint64_t count=1;
    unsigned seed=0;
    bool have_seed=false;
    int fixed_state=-1;
    for (int i=1;i<argc;++i) {
        std::string key(argv[i]);
        if (key=="--help") {
            std::cout << "--parameters FILE --sequence AA --count N --seed UINT32 --out PREFIX "
                      << "[--sampler author_full|upstream] [--fixed-state 0..74] "
                      << "[--mode audit --angles FILE]\n";
            return 0;
        }
        require(i+1<argc, "Missing option value");
        std::string value(argv[++i]);
        if (key=="--parameters") parameters=value;
        else if (key=="--sequence") sequence=value;
        else if (key=="--out") output=value;
        else if (key=="--mode") mode=value;
        else if (key=="--sampler") sampler=value;
        else if (key=="--angles") angles_input=value;
        else if (key=="--count") count=integer(value, 1000000000ULL);
        else if (key=="--seed") { seed=unsigned(integer(value, 4294967295ULL)); have_seed=true; }
        else if (key=="--fixed-state") fixed_state=int(integer(value, 74));
        else throw std::runtime_error("Unknown option: "+key);
    }
    require(!parameters.empty() && !sequence.empty() && sequence.size() <= 1000000 && !output.empty(),
            "Require parameter path, nonempty sequence (<=1e6 residues), output prefix");
    require(mode=="sample" || mode=="audit", "Mode must be sample or audit");
    require(sampler=="author_full" || sampler=="upstream", "Invalid sampler");
    require(have_seed && count>0, "Require explicit uint32 seed and positive count");
    const std::uint16_t little=1;
    require(*reinterpret_cast<const char*>(&little)==1 && sizeof(double)==8 && sizeof(std::int32_t)==4,
            "NPY writer requires little-endian IEEE float64 and int32");
    fresh(output+".json");
    const int length=int(sequence.size());
    std::vector<int> aa(length);
    for (int i=0;i<length;++i) {
        std::size_t index=alphabet.find(sequence[i]);
        require(index != std::string::npos, "Noncanonical amino acid"); aa[i]=int(index);
    }
    Params params(parameters, mode=="sample" && sampler=="author_full");
    RandomNumberEngine rng(seed);
    StableFB5 model(length, parameters, &rng);
    require(model.hiddenNode->Hsize==K, "Expected exactly 75 hidden states");
    model.logSpace=true;
    model.aaNode->set_sequence(aa);
    model.ssNode->fixed=false;
    model.angleNode->fixed=false;
    model.hiddenNode->fixed=false;
    model.initialized=true;
    if (mode=="audit") { audit(model, angles_input, output+".json"); return 0; }
    double log_aa=model.forward_log(0, length);
    require(std::isfinite(log_aa), "AA sequence has zero probability");
    // Geometry and SS are unfixed: forward depends ONLY on observed AA.
    // fw is reusable across independent hidden paths; no MCMC/Gibbs warmup.
    std::vector<std::unique_ptr<AuthorFull> > kernels;
    for (int h=0;h<K;++h)
        kernels.emplace_back(new AuthorFull(params.k[h], params.b[h], params, h, rng));
    for (const char *suffix : {".angles.npy", ".ca.npy", ".hidden.npy", ".ss.npy"}) fresh(output+suffix);
    Npy angle_file(output+".angles.npy", "<f8", {count, std::uint64_t(length), 2});
    Npy ca_file(output+".ca.npy", "<f8", {count, std::uint64_t(length), 3});
    Npy hidden_file(output+".hidden.npy", "<i4", {count, std::uint64_t(length)});
    Npy ss_file(output+".ss.npy", "<i4", {count, std::uint64_t(length)});
    std::vector<double> angles(2*length);
    std::vector<std::int32_t> hidden(length), ss(length);
    for (std::uint64_t sample=0;sample<count;++sample) {
        if (fixed_state<0) model.sample_conditioned_hidden(length);
        else for (int i=0;i<length;++i) model.hiddenNode->seq[i]=fixed_state;
        for (int i=0;i<length;++i) {
            const int h=model.hiddenNode->seq[i];
            require(h>=0 && h<K, "Invalid hidden state");
            hidden[i]=h;
            // Explicit RNG avoids any library-global RNG ownership ambiguity.
            ss[i]=DiscreteSampler::sample(params.ss[h], NULL, &rng);
            if (sampler=="author_full") kernels[h]->sample(&angles[2*i]);
            else {
                Vector_nD draw=(*model.angleNode)[h]->sampler->sample();
                angles[2*i]=draw[0]; angles[2*i+1]=draw[1];
            }
        }
        angle_file.write(angles); ca_file.write(ca_coordinates(angles, length));
        hidden_file.write(hidden); ss_file.write(ss);
    }
    angle_file.close(); ca_file.close(); hidden_file.close(); ss_file.close();
    std::uint64_t proposals=0;
    for (const auto &kernel : kernels) proposals+=kernel->attempts;
    std::ofstream out((output+".json").c_str()); out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17)
        << "{\"schema\":1,\"complete\":true,\"model\":\"FB5_HMM_75\",\"sequence\":" << quote(sequence)
        << ",\"parameters\":" << quote(parameters) << ",\"sampler\":" << quote(sampler)
        << ",\"support\":" << quote(sampler=="author_full" ? "full_sphere" : "vendor_dependent_diagnostic_only")
        << ",\"count\":" << count << ",\"length\":" << length << ",\"seed\":" << seed
        << ",\"hidden_sampler\":\"centered_log_backward_sampling\""
        << ",\"fixed_state\":" << fixed_state << ",\"author_kernel_proposals\":" << proposals
        << ",\"conditioning\":" << quote(fixed_state<0 ? "AA_only;SS_marginalized" : "fixed_H_diagnostic")
        << ",\"log_sequence_probability\":" << log_aa
        << ",\"angles\":\"theta_inner_center_i;tau_signed_CA_i-2_to_i+1;radian;unobserved_termini_latent\""
        << ",\"ca\":\"3.8_Angstrom_bonds;theta1_first_bend;tau2_first_torsion;calcDihedral_sign\""
        << ",\"source\":\"BackboneDBN_0.24_author_HMM_and_full_support_FB5_kernel;LGPL-3.0-or-later\"}\n";
    out.flush(); out.close();
    return 0;
}
}

int main(int argc, char **argv) {
    try { return run(argc, argv); }
    catch (const std::exception &error) {
        std::cerr << "FB5 bridge failed: " << error.what()
                  << ". Partial arrays without final complete metadata must not be used.\n";
        return 1;
    }
    catch (...) {
        std::cerr << "FB5 bridge failed in upstream library. Discard partial output.\n";
        return 1;
    }
}
