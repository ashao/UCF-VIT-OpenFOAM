
#include "pFromVITSolver.H"
#include "volFields.H"
#include "pointFields.H"
#include "IOobject.H"

namespace Foam
{

pFromVITSolver::pFromVITSolver(const fvMesh& mesh)
:
    mesh_(mesh),
    client_(),
    featuresName_("featureArray"),
    predictionName_("predictedPressure"),
    modelName_("VIT-P")
{
    // Get mesh points
    meshPoints_ = &mesh_.points();

}


void pFromVITSolver::solve(const volVectorField& U, volScalarField& p)
{
    Info << "Computing pressure from vision transformer" << nl;

    // Expected structured grid dimensions
    const label Nx = 16, Ny = 16, Nz = 16, Nc = 6, Ntot = Nx*Ny*Nz;

    // Allocate a 4D tensor: [Nx][Ny][Nz][6]
    List<List<List<FixedList<scalar,Nc>>>> T(Nx);
    for (label i = 0; i < Nx; ++i)
    {
        T[i].setSize(Ny);
        for (label j = 0; j < Ny; ++j)
        {
            T[i][j].setSize(Nz);
        }
    }

    // Access cell centre coordinates and velocity components
    const vectorField& Ccells = mesh_.C().internalField();
    const vectorField& Ucells = U.internalField();

    // Fill tensor: map linear cell index -> (i,j,k)
    for (label cellI = 0; cellI < Ntot; ++cellI)
    {
        const label i = cellI % Nx;
        const label j = (cellI / Nx) % Ny;
        const label k = (cellI / (Nx*Ny)) % Nz;

        const vector& c = Ccells[cellI]; // (x,y,z)
        const vector& u = Ucells[cellI]; // (u,v,w)

        FixedList<scalar,Nc> row;
        row[0] = c.x();
        row[1] = c.y();
        row[2] = c.z();
        row[3] = u.x();
        row[4] = u.y();
        row[5] = u.z();

        T[i][j][k] = row;
    }

    // Do the infernece loop
    client_.put_tensor(
        featuresName_,
        T.data(),
        {Nx, Ny, Nz, Nc},
        SRTensorTypeDouble,
        SRMemLayoutContiguous
    );
    client_.run_model(
        "model",
        {featuresName_},
        {predictionName_}
    );
    client_.unpack_tensor(
        predictionName_,
        p.data(),
        {size_t(p.size())},
        SRTensorTypeDouble,
        SRMemLayoutContiguous
    );

    p.relax(); // harmless; marks we touched p
    p.correctBoundaryConditions();
}

} // End namespace Foam
