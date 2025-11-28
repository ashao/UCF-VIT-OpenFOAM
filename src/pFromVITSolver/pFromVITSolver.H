#ifndef pFromVITSolver_H
#define pFromVITSolver_H

#include "fvMesh.H"
#include "volFields.H"
#include "pointFields.H"


#include "typeInfo.H"
#include "client.h"

namespace Foam
{

class pFromVITSolver
{
private:
    // References to mesh and fields
    const fvMesh& mesh_;
    const volVectorField* U_;       // Pointer to velocity field
    const pointField* meshPoints_;  // Pointer to mesh points

    SmartRedis::Client client_;

    const word featuresName_;
    const word predictionName_;
    const word modelName_;

public:

    // Constructor
    pFromVITSolver(const fvMesh& mesh);

    // Member functions
    void solve(const volVectorField& U, volScalarField& p);
};

} // End namespace Foam

#endif
