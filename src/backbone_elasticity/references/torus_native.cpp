// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2006-2008 Wouter Boomsma.
// Adapted from BackboneDBN 0.24: https://sourceforge.net/projects/phaistos/files/BackboneDBN/0.24/
// Modified bridge: stable normalization/sampling and corrected backbone geometry.
// Retains original LGPL-3.0-or-later licensing; see third_party/COPYING{,.LESSER}.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
#include "backboneDBN_torus.h"
#include "utils/enghHuberConstants.h"
#include "utils/netlib/functions.h"

double vonMisesSampler(double, double,
    boost::variate_generator<RandomNumberEngine&, boost::uniform_real<> >&);

namespace {
const std::string alphabet = "ACDEFGHIKLMNPQRSTVWY";
const unsigned states = 55;
typedef std::vector<std::vector<double> > Matrix;

bool finite_number(double x) { return std::isfinite(x); }

unsigned long parse_integer(const std::string &s, unsigned long limit, const char *name) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error(std::string(name)+" must be unsigned decimal");
    char *end = NULL;
    errno = 0;
    unsigned long value = std::strtoul(s.c_str(), &end, 10);
    if (errno == ERANGE || *end || value > limit)
        throw std::runtime_error(std::string(name)+" is out of range");
    return value;
}

std::vector<double> vector_parameter(Parameters &p, const char *type,
                                     const char *node, const char *field) {
    std::vector<double> v = p.getNodeParameters<std::vector<double> >(type, node, field);
    if (v.size() != states) throw std::runtime_error(std::string("Expected 55 entries: ")+field);
    for (unsigned i=0; i<v.size(); ++i)
        if (!finite_number(v[i])) throw std::runtime_error("Nonfinite parameter");
    return v;
}

Matrix matrix_parameter(Parameters &p, const char *type, const char *node,
                        const char *field, unsigned columns=0) {
    Matrix v = p.getNodeParameters<Matrix>(type, node, field);
    if (v.size() != states || v.empty() || v[0].empty())
        throw std::runtime_error(std::string("Expected 55 matrix rows: ")+field);
    if (!columns) columns = v[0].size();
    for (unsigned i=0; i<v.size(); ++i) {
        if (v[i].size() != columns) throw std::runtime_error("Wrong matrix columns");
        for (unsigned j=0; j<columns; ++j)
            if (!finite_number(v[i][j])) throw std::runtime_error("Nonfinite matrix parameter");
    }
    return v;
}

void check_probability(const std::vector<double> &v) {
    double sum=0;
    for (unsigned j=0; j<v.size(); ++j) {
        if (v[j]<0) throw std::runtime_error("Negative probability");
        sum += v[j];
    }
    if (std::fabs(sum-1)>2e-6) throw std::runtime_error("Unnormalized probability");
}

void require_complete_parameters(Parameters &p) {
    check_probability(vector_parameter(p, "DISCRETE", "HIDDEN", "START"));
    check_probability(vector_parameter(p, "DISCRETE", "HIDDEN", "DOMINANT-EIGENVECTOR"));
    const char *nodes[] = {"HIDDEN", "AA", "SS", "CIS"};
    const unsigned widths[] = {55, 20, 3, 2};
    for (unsigned i=0; i<4; ++i) {
        Matrix m = matrix_parameter(p, "DISCRETE", nodes[i], i ? "EMISSION" : "TRANSITION", widths[i]);
        for (unsigned j=0; j<m.size(); ++j) check_probability(m[j]);
    }
    Matrix k = matrix_parameter(p, "TORUS", "TORUS", "KAPPA", 3);
    matrix_parameter(p, "TORUS", "TORUS", "MU", 2);
    vector_parameter(p, "TORUS", "TORUS", "LOGNORMCONST");
    vector_parameter(p, "TORUS", "TORUS", "SCALE-ENVELOPE");
    Matrix ek = matrix_parameter(p, "TORUS", "TORUS", "KAPPA-ENVELOPE");
    matrix_parameter(p, "TORUS", "TORUS", "MU-ENVELOPE", ek[0].size());
    Matrix ep = matrix_parameter(p, "TORUS", "TORUS", "PROPORTION-ENVELOPE", ek[0].size());
    for (unsigned h=0; h<states; ++h) {
        if (k[h][0]<0 || k[h][1]<0) throw std::runtime_error("Negative k1/k2");
        check_probability(ep[h]);
        for (unsigned j=0; j<ek[h].size(); ++j)
            if (ek[h][j]<0) throw std::runtime_error("Negative envelope concentration");
    }
    // Construction of the legacy TorusNode now cannot generate/write caches.
}

double wrap(double x) { return std::remainder(x, 2*M_PI); }
double log_i0(double x) { return std::fabs(x)+std::log(i0e(x)); }

struct AngularState {
    std::vector<double> k, mu, ek, em, ep;
    std::vector<double> log_ep, log_i0_ek;
    double logz, logscale, log_two_pi;
    double log_target(double y) const {
        double radius = std::hypot(k[0]-k[2]*std::cos(y), k[2]*std::sin(y));
        return std::log(2*M_PI)+log_i0(radius)+k[1]*std::cos(y)-logz;
    }
    double log_proposal(double y) const {
        std::vector<double> terms(ek.size());
        double maximum = -std::numeric_limits<double>::infinity();
        for (unsigned j=0; j<ek.size(); ++j) {
            // Cache transcendental constants without reassociating the original
            // additions/subtractions: rejection decisions must remain bitwise.
            terms[j] = log_ep[j]+ek[j]*std::cos(y-em[j])-log_i0_ek[j]-log_two_pi;
            maximum = std::max(maximum, terms[j]);
        }
        double mass=0;
        for (unsigned j=0; j<ek.size(); ++j) mass += std::exp(terms[j]-maximum);
        return maximum+std::log(mass);
    }
    void certify() {
        // log marginal derivative <= k2+|k3|. Mixture derivative <= max ek.
        const unsigned grid=16384;
        double maximum = -std::numeric_limits<double>::infinity();
        for (unsigned i=0; i<grid; ++i) {
            double y = -M_PI + 2*M_PI*i/grid;
            maximum = std::max(maximum, log_target(y)-log_proposal(y));
        }
        double derivative = k[1]+std::fabs(k[2])+*std::max_element(ek.begin(), ek.end());
        logscale = maximum+derivative*M_PI/grid+1e-8;
        if (!finite_number(logscale)) throw std::runtime_error("Invalid rejection bound");
    }
};

// This CRTP extension uses the original HMM directly but avoids constructing
// TorusNode, whose constructor recomputes an approximate normalizer even when
// supplied a valid exact cache. It introduces no new statistical parameters.
class ControlledDBN : public BackboneDBN<ControlledDBN> {
    boost::variate_generator<RandomNumberEngine&, boost::uniform_real<> > uniform;
    std::vector<AngularState> distributions;
    std::vector<std::vector<double> > angles;
    std::vector<double*> angle_pointers;
    bool forward_cached;
    double cached_forward_ll;
    std::vector<int> cached_observations;

    double vm(double k, double mean) {
        if (k<=1e-5) {
            // Exact uniform-proposal rejection for small k; k=0 is uniform.
            for (;;) {
                double x = (2*uniform()-1)*M_PI;
                if (std::log(uniform()) <= k*(std::cos(x)-1)) return wrap(x+mean);
            }
        }
        return wrap(vonMisesSampler(k, wrap(mean), uniform));
    }
    void angle_sample(unsigned h, double *out) {
        const AngularState &d = distributions[h];
        double y=0;
        bool accepted=false;
        for (unsigned long trials=0; trials<10000000UL; ++trials) {
            double u = uniform(), cumulative=0;
            unsigned component=d.ek.size()-1;
            for (unsigned j=0; j<d.ek.size(); ++j) {
                cumulative += d.ep[j];
                if (u<cumulative) { component=j; break; }
            }
            y = vm(d.ek[component], d.em[component]);
            double logaccept = d.log_target(y)-d.log_proposal(y)-d.logscale;
            if (logaccept>1e-7) throw std::runtime_error("Rejection envelope was violated");
            if (std::log(uniform()) < logaccept) { accepted=true; break; }
        }
        if (!accepted) throw std::runtime_error("Rejection sampler exhausted proposal limit");
        double a=d.k[0]-d.k[2]*std::cos(y), b=-d.k[2]*std::sin(y);
        out[0] = wrap(vm(std::hypot(a,b), std::atan2(b,a))+d.mu[0]);
        out[1] = wrap(y+d.mu[1]);
    }
public:
    DiscreteNode<ControlledDBN> *cisNode;
    ControlledDBN(int length, Parameters &p, RandomNumberEngine *rng)
        : BackboneDBN<ControlledDBN>(rng), uniform(*rng, boost::uniform_real<>(0,1)),
          angles(length, std::vector<double>(2)), angle_pointers(length),
          forward_cached(false), cached_forward_ll(0), cisNode(NULL) {
        BackboneDBN<ControlledDBN>::init(length, p, NORMAL, NORMAL);
        cisNode = new DiscreteNode<ControlledDBN>("CIS", p, this);
        cisNode->init(length);
        Matrix k=matrix_parameter(p,"TORUS","TORUS","KAPPA",3);
        Matrix mu=matrix_parameter(p,"TORUS","TORUS","MU",2);
        Matrix ek=matrix_parameter(p,"TORUS","TORUS","KAPPA-ENVELOPE");
        Matrix em=matrix_parameter(p,"TORUS","TORUS","MU-ENVELOPE");
        Matrix ep=matrix_parameter(p,"TORUS","TORUS","PROPORTION-ENVELOPE");
        std::vector<double> logz=vector_parameter(p,"TORUS","TORUS","LOGNORMCONST");
        for (unsigned h=0; h<states; ++h) {
            AngularState d;
            d.k=k[h]; d.mu=mu[h]; d.ek=ek[h]; d.em=em[h]; d.ep=ep[h]; d.logz=logz[h];
            double sum=0;
            for (unsigned j=0; j<d.ep.size(); ++j) sum+=d.ep[j];
            for (unsigned j=0; j<d.ep.size(); ++j) d.ep[j]/=sum;
            d.log_two_pi=std::log(2*M_PI);
            for (unsigned j=0; j<d.ep.size(); ++j) {
                d.log_ep.push_back(std::log(d.ep[j]));
                d.log_i0_ek.push_back(log_i0(d.ek[j]));
            }
            d.certify();
            distributions.push_back(d);
        }
        for (int i=0; i<length; ++i) angle_pointers[i]=&angles[i][0];
    }
    ~ControlledDBN() { delete cisNode; }
    double **angle_data() { return &angle_pointers[0]; }
    double _get_emission(int pos, int h, bool backup=false) {
        return BackboneDBN<ControlledDBN>::_get_emission(pos,h,backup);
    }
    double _get_emission_log(int pos, int h, bool backup=false) {
        return BackboneDBN<ControlledDBN>::_get_emission_log(pos,h,backup);
    }
    double forward_log(int start, int end, bool backup=false) {
        // In this bridge parameters never change. Full AA-only messages depend
        // on AA observations, not the sampled hidden/SS/cis/angle values.
        // Keep SS latent (marginalized), and invalidate on any other request.
        bool cacheable=start==0 && end==this->size() && !backup &&
            this->aaNode->fixed && !this->ssNode->fixed &&
            !this->hiddenNode->fixed && !cisNode->fixed;
        std::vector<int> observations;
        if (cacheable) {
            observations.reserve(4*static_cast<std::size_t>(end));
            for (int i=0; i<end; ++i) {
                observations.push_back(this->aaNode->seq[i]);
                observations.push_back(this->aaNode->seq_observed[i]);
                observations.push_back(this->ssNode->seq_observed[i]);
                observations.push_back(cisNode->seq_observed[i]);
            }
            if (forward_cached && observations==cached_observations)
                return cached_forward_ll;
        }
        forward_cached=false;
        double ll=BackboneDBN<ControlledDBN>::forward_log(start,end,backup);
        if (!finite_number(ll)) throw std::runtime_error("Zero probability in controlled forward pass");
        // Upstream's backtrack converts unscaled log messages with exp().
        // Center every row before that conversion, retaining the true ll.
        for (int i=0; i<end-start; ++i) {
            double maximum=*std::max_element(this->fw[i],this->fw[i]+states);
            if (!finite_number(maximum)) throw std::runtime_error("Unreachable forward row");
            for (unsigned h=0; h<states; ++h) this->fw[i][h]-=maximum;
        }
        if (cacheable) {
            cached_observations.swap(observations);
            cached_forward_ll=ll;
            forward_cached=true;
        }
        return ll;
    }
    double backtrack_log(int start, int end, bool sampling=true) {
        if (!sampling || start!=0 || end!=this->size())
            throw std::runtime_error("Controlled bridge samples complete sequences only");
        double **transition=this->hiddenNode->get_transition_log_matrix();
        int next=-1;
        double path_logp=0;
        for (int i=end-start-1; i>=0; --i) {
            std::vector<double> p(states);
            for (unsigned h=0; h<states; ++h)
                p[h]=this->fw[i][h]+(next<0 ? 0 : transition[h][next]);
            double maximum=*std::max_element(p.begin(),p.end());
            if (!finite_number(maximum)) throw std::runtime_error("Unreachable backward conditional");
            for (unsigned h=0; h<states; ++h) p[h]-=maximum;
            double normalization=0;
            int h=DiscreteSampler::sample_log(p,&normalization,this->random_number_engine);
            if (h<0 || h>=static_cast<int>(states) || !(normalization>0))
                throw std::runtime_error("Invalid backward draw");
            path_logp+=p[h]-std::log(normalization);
            this->hiddenNode->seq[i]=h;
            next=h;
        }
        return path_logp;
    }
    void resample(int start=-1, int end=-1) {
        if (start<0) start=0;
        if (end<0) end=this->size();
        if (!this->initialized) { this->init_sequences(); return; }
        BackboneDBN<ControlledDBN>::resample(start,end);
        for (int i=start; i<end; ++i) angle_sample(this->hiddenNode->seq[i], &angles[i][0]);
        cisNode->resample(start,end);
    }
    void accept() { BackboneDBN<ControlledDBN>::accept(); cisNode->accept(); }
private:
    ControlledDBN(const ControlledDBN &);
    ControlledDBN &operator=(const ControlledDBN &);
};

double **angle_data(ControlledDBN &model) { return model.angle_data(); }
double **angle_data(BackboneDBN_Torus &model) { return model.angleNode->seq; }

double bond_length(atomEnum a, atomEnum b, residueEnum residue) {
    double sd=0;
    return bondLengthConstants(a,b,residue,&sd);
}
double bond_angle(atomEnum a, atomEnum b, atomEnum c, residueEnum residue) {
    double sd=0;
    return bondAngleConstants(a,b,c,residue,&sd);
}

std::vector<Vector_3D> author_backbone(const std::vector<int> &aa,
                                      double **angles, const int *cis) {
    std::vector<Vector_3D> xyz(aa.size()*3);
    for (unsigned i=0; i<aa.size(); ++i) {
        const residueEnum residue=static_cast<residueEnum>(aa[i]);
        atomEnum current_atom=N, previous_atom=C, before_previous_atom=CA;
        for (int j=0; j<3; ++j) {
            unsigned index=3*i+j;
            if (i==0 && j==0) xyz[index]=Vector_3D(0,0,0);
            else if (i==0 && j==1)
                xyz[index]=Vector_3D(bond_length(current_atom,previous_atom,residue),0,0);
            else {
                const Vector_3D v1=xyz[index-1], v2=xyz[index-2];
                const Vector_3D v3=(i==0 && j==2) ? Vector_3D(0,-1,0) : xyz[index-3];
                double angle=bond_angle(before_previous_atom,previous_atom,current_atom,residue);
                double dihedral;
                if (previous_atom==N) dihedral=cis[i]==0 ? M_PI : 0;
                else if (previous_atom==CA) dihedral=angles[i][0];
                else dihedral=angles[i-1][1];
                double length=bond_length(previous_atom,current_atom,residue);
                const Vector_3D displacement(length*std::cos(M_PI-angle),
                    length*std::cos(M_PI-dihedral)*std::sin(M_PI-angle),
                    length*std::sin(M_PI-dihedral)*std::sin(M_PI-angle));
                // The preceding bond can belong to residue i-1. For example,
                // placing N_Gly after Phe sees the actual CA_Phe-C_Phe bond
                // (1.525 A), not Gly's 1.516 A CA-C constant. Dividing by the
                // latter makes bc/nbc nonunit and changes the sampled torsion.
                // Normalize actual placed coordinates so the basis is a rotation.
                const Vector_3D bc=(v1-v2).normalize();
                const Vector_3D normal=crossProduct(v1-v3,bc).normalize();
                const Vector_3D nbc=crossProduct(bc,normal).normalize();
                const Matrix_3D basis(bc,nbc,normal,true);
                xyz[index]=basis*displacement+v1;
            }
            for (int axis=0; axis<3; ++axis)
                if (!finite_number(xyz[index][axis])) throw std::runtime_error("Nonfinite reconstruction");
            before_previous_atom=previous_atom;
            previous_atom=current_atom;
            current_atom=static_cast<atomEnum>((current_atom+1)%3);
        }
    }
    return xyz;
}

FILE *exclusive_file(const std::string &path) {
    int fd=::open(path.c_str(), O_WRONLY|O_CREAT|O_EXCL, 0666);
    if (fd<0) throw std::runtime_error("Cannot exclusively create "+path);
    FILE *file=::fdopen(fd,"wb");
    if (!file) { ::close(fd); throw std::runtime_error("fdopen failed"); }
    return file;
}

class NpyWriter {
    FILE *file;
    std::size_t expected, written;
public:
    NpyWriter(const std::string &path, const char *dtype,
              const std::vector<std::size_t> &shape, std::size_t itemsize)
        : file(NULL), expected(itemsize), written(0) {
        for (unsigned i=0; i<shape.size(); ++i) {
            if (shape[i] && expected>std::numeric_limits<std::size_t>::max()/shape[i])
                throw std::runtime_error("NPY array size overflow");
            expected*=shape[i];
        }
        std::ostringstream dimensions;
        dimensions<<"(";
        for (unsigned i=0; i<shape.size(); ++i) dimensions<<shape[i]<<", ";
        dimensions<<")";
        std::string header="{'descr': '"+std::string(dtype)+"', 'fortran_order': False, 'shape': "+dimensions.str()+", }";
        std::size_t padding=(64-(10+header.size()+1)%64)%64;
        header+=std::string(padding,' ')+"\n";
        if (header.size()>65535) throw std::runtime_error("NPY header too large");
        file=exclusive_file(path);
        const unsigned char magic[]={0x93,'N','U','M','P','Y',1,0,
            static_cast<unsigned char>(header.size()%256), static_cast<unsigned char>(header.size()/256)};
        if (std::fwrite(magic,1,10,file)!=10 || std::fwrite(header.data(),1,header.size(),file)!=header.size())
            throw std::runtime_error("NPY header write failed");
    }
    void append(const void *data, std::size_t size) {
        if (size>expected-written || std::fwrite(data,1,size,file)!=size)
            throw std::runtime_error("NPY payload write failed");
        written+=size;
    }
    void close() {
        if (!file || written!=expected) throw std::runtime_error("Incomplete NPY payload");
        int result=std::fclose(file); file=NULL;
        if (result) throw std::runtime_error("NPY close failed");
    }
    ~NpyWriter() { if (file) std::fclose(file); }
private:
    NpyWriter(const NpyWriter &);
    NpyWriter &operator=(const NpyWriter &);
};

std::string json_string(const std::string &s) {
    std::ostringstream out; out<<'"';
    for (unsigned i=0; i<s.size(); ++i) {
        unsigned char c=s[i];
        if (c=='"' || c=='\\') out<<'\\'<<c;
        else if (c<32) out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<static_cast<int>(c)<<std::dec;
        else out<<c;
    }
    out<<'"'; return out.str();
}

struct Options { std::string parameters, sequence, prefix, engine, probe; unsigned seed; unsigned long count; };

void probe_densities(Parameters &p, const Options &options) {
    if (options.probe.empty()) return;
    std::ifstream input(options.probe.c_str());
    if (!input) throw std::runtime_error("Cannot read angle probe");
    std::vector<double> values;
    double phi,psi;
    Matrix k=matrix_parameter(p,"TORUS","TORUS","KAPPA",3);
    Matrix mu=matrix_parameter(p,"TORUS","TORUS","MU",2);
    std::vector<double> z=vector_parameter(p,"TORUS","TORUS","LOGNORMCONST");
    while (input>>phi>>psi) {
        if (!finite_number(phi) || !finite_number(psi)) throw std::runtime_error("Nonfinite probe");
        for (unsigned h=0; h<states; ++h) {
            double x=phi-mu[h][0], y=psi-mu[h][1];
            values.push_back(k[h][0]*std::cos(x)+k[h][1]*std::cos(y)-k[h][2]*std::cos(x-y)-z[h]);
        }
    }
    if (!input.eof() || values.empty()) throw std::runtime_error("Malformed or empty probe");
    NpyWriter output(options.prefix+"_probe.npy","<f8",{values.size()/states,states},8);
    output.append(&values[0],values.size()*8); output.close();
}

template <typename Model>
void sample(Model &model, Parameters &p, const Options &options, RandomNumberEngine &rng) {
    const std::size_t length=options.sequence.size(), count=options.count;
    std::vector<int> aa(length);
    for (std::size_t i=0; i<length; ++i) aa[i]=alphabet.find(options.sequence[i]);
    model.logSpace=true;
    model.aaNode->set_sequence(aa);
    model.aaNode->fixed=true;
    model.ssNode->fixed=false;
    model.hiddenNode->fixed=false;
    model.cisNode->fixed=false;
    if (model.hiddenNode->Hsize!=55 || model.random_number_engine!=&rng)
        throw std::runtime_error("Wrong state count or RNG ownership");
    double sequence_ll=model.forward_log(0,length);
    if (!finite_number(sequence_ll)) throw std::runtime_error("Zero/invalid sequence probability");
    if (options.engine=="upstream" && sequence_ll < -650)
        throw std::runtime_error("Legacy upstream backtracking underflows on this long sequence; use controlled");
    std::string rng_initial=random_get_seed_string(rng);
    NpyWriter ca(options.prefix+"_ca.npy","<f8",{count,length,3},8);
    NpyWriter backbone(options.prefix+"_backbone.npy","<f8",{count,length,3,3},8);
    NpyWriter angle(options.prefix+"_angles.npy","<f8",{count,length,2},8);
    NpyWriter cisout(options.prefix+"_cis.npy","|i1",{count,length},1);
    NpyWriter hidden(options.prefix+"_hidden.npy","<i4",{count,length},4);
    NpyWriter ss(options.prefix+"_ss.npy","|i1",{count,length},1);
    NpyWriter mask(options.prefix+"_mask.npy","|b1",{length,2},1);
    NpyWriter cmask(options.prefix+"_cis_mask.npy","|b1",{length},1);
    for (std::size_t i=0; i<length; ++i) {
        unsigned char am[2]={static_cast<unsigned char>(i>0),static_cast<unsigned char>(i+1<length)};
        unsigned char cm=i>0;
        mask.append(am,2); cmask.append(&cm,1);
    }
    mask.close(); cmask.close();
    for (std::size_t s=0; s<count; ++s) {
        if (!s) model.init_sequences();
        else { model.resample(); model.accept(); }
        double **angles=angle_data(model);
        const int *cis=model.cisNode->seq;
        std::vector<Vector_3D> xyz=author_backbone(aa,angles,cis);
        for (std::size_t i=0; i<length; ++i) {
            if (model.aaNode->seq[i]!=aa[i] || !finite_number(angles[i][0]) ||
                !finite_number(angles[i][1]) || (cis[i]!=0 && cis[i]!=1) ||
                model.hiddenNode->seq[i]<0 || model.hiddenNode->seq[i]>=55 ||
                model.ssNode->seq[i]<0 || model.ssNode->seq[i]>=3)
                throw std::runtime_error("Invalid native sample");
            for (int atom=0; atom<3; ++atom) {
                double triple[3]={xyz[3*i+atom][0],xyz[3*i+atom][1],xyz[3*i+atom][2]};
                backbone.append(triple,24);
                if (atom==1) ca.append(triple,24);
            }
            angle.append(angles[i],16);
            std::int8_t c=cis[i], secondary=model.ssNode->seq[i];
            std::int32_t h=model.hiddenNode->seq[i];
            cisout.append(&c,1); hidden.append(&h,4); ss.append(&secondary,1);
        }
    }
    ca.close(); backbone.close(); angle.close(); cisout.close(); hidden.close(); ss.close();
    probe_densities(p,options);
    std::ostringstream meta;
    meta.imbue(std::locale::classic()); meta<<std::setprecision(17);
    meta<<"{\n  \"complete\": true,\n  \"model\": \"TorusDBN_2008_55_states\",\n"
        <<"  \"sequence\": "<<json_string(options.sequence)<<",\n"
        <<"  \"parameters\": "<<json_string(options.parameters)<<",\n"
        <<"  \"seed\": "<<options.seed<<", \"count\": "<<count<<", \"length\": "<<length<<",\n"
        <<"  \"engine\": "<<json_string(options.engine)<<",\n"
        <<"  \"sequence_log_likelihood\": "<<sequence_ll<<",\n"
        <<"  \"rng\": \"upstream Boost mt19937; one owner per process\",\n"
        <<"  \"rng_initial\": "<<json_string(rng_initial)<<",\n"
        <<"  \"rng_final\": "<<json_string(random_get_seed_string(rng))<<",\n"
        <<"  \"conditioning\": \"AA only; SS,angles,cis latent; NORMAL start/transition\",\n"
        <<"  \"units\": \"radians, Angstrom; zero-based array indices\",\n"
        <<"  \"cis_convention\": \"0 trans, 1 cis; incoming CA[i-1]-C[i-1]-N[i]-CA[i]\",\n"
        <<"  \"termini\": \"phi[0],psi[L-1],cis[0] sampled latent, excluded by masks\",\n"
        <<"  \"reconstruction\": \"author N/CA/C Engh-Huber placement; corrected orthonormal frame\",\n"
        <<"  \"reconstruction_correction\": \"normalize placed preceding bond; never divide by current-residue constant\",\n"
        <<"  \"controlled_cache_recertified\": "<<(options.engine=="controlled" ? "true" : "false")<<"\n}\n";
    FILE *metadata=exclusive_file(options.prefix+".json");
    std::string text=meta.str();
    bool ok=std::fwrite(text.data(),1,text.size(),metadata)==text.size();
    if (std::fclose(metadata)!=0 || !ok) throw std::runtime_error("Metadata write failed");
}

int run(int argc,char **argv) {
    const std::uint16_t endian=1;
    if (*reinterpret_cast<const unsigned char*>(&endian)!=1 || sizeof(double)!=8)
        throw std::runtime_error("This NPY bridge requires little-endian IEEE float64");
    Options o; o.seed=0; o.count=1; o.engine="controlled"; bool seed_given=false;
    for (int i=1; i<argc; ++i) {
        std::string key=argv[i];
        if (key=="--help") {
            std::cout<<"--parameters FILE --sequence AA --seed UINT32 --count N --out-prefix PREFIX"
                     <<" [--engine controlled|upstream] [--probe-angles TEXT_TWO_COLUMNS]\n";
            return 0;
        }
        if (++i==argc) throw std::runtime_error("Missing option value");
        std::string value=argv[i];
        if (key=="--parameters") o.parameters=value;
        else if (key=="--sequence") o.sequence=value;
        else if (key=="--out-prefix") o.prefix=value;
        else if (key=="--engine") o.engine=value;
        else if (key=="--probe-angles") o.probe=value;
        else if (key=="--seed") { o.seed=parse_integer(value,4294967295UL,"seed"); seed_given=true; }
        else if (key=="--count") o.count=parse_integer(value,std::numeric_limits<unsigned long>::max(),"count");
        else throw std::runtime_error("Unknown option "+key);
    }
    if (o.parameters.empty() || o.sequence.empty() || o.prefix.empty() || !seed_given || !o.count ||
        o.sequence.size()>static_cast<unsigned>(std::numeric_limits<int>::max()) ||
        (o.engine!="controlled" && o.engine!="upstream")) throw std::runtime_error("Invalid required arguments");
    for (std::size_t i=0; i<o.sequence.size(); ++i)
        if (alphabet.find(o.sequence[i])==std::string::npos) throw std::runtime_error("Noncanonical sequence");
    std::ifstream existing((o.prefix+".json").c_str());
    if (existing.good()) throw std::runtime_error("Output metadata already exists");
    Parameters parameters(o.parameters);
    require_complete_parameters(parameters);
    RandomNumberEngine rng(o.seed);
    if (o.engine=="controlled") {
        ControlledDBN model(o.sequence.size(),parameters,&rng);
        sample(model,parameters,o,rng);
    } else {
        BackboneDBN_Torus model(o.sequence.size(),o.parameters,NORMAL,NORMAL,true,&rng);
        model.angleNode->fixed=false;
        sample(model,parameters,o,rng);
    }
    return 0;
}
} // namespace

int main(int argc,char **argv) {
    try { return run(argc,argv); }
    catch (const std::exception &e) { std::cerr<<"Torus bridge failed: "<<e.what()<<"\n"; }
    catch (...) { std::cerr<<"Torus bridge failed with upstream exception\n"; }
    std::cerr<<"Partial output is not a successful sample; require the JSON completion marker.\n";
    return 1;
}
